//! Pure-Rust Qwen3 & Qwen3.5 Compiler Weight-Geometry Extractor (`numerics::qwen_checkpoint`),
//! replacing `portia_qwen_stdio_worker.py::extract_compiler_weight_geometry`.

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::lowering::ModelGeometryTables;
use crate::numerics::checkpoint::io::{
    inspect_exact_safetensor_matrix_2d_shape, load_downstream_swiglu_block_with_convention,
    load_exact_safetensor_f64, load_exact_selective_bf16_rows, load_optional_safetensor_f64,
    load_qwen35_deltanet_layer, load_qwen_attention_layer, load_qwen35_gqa_pointer_layer,
    load_w_u_top_singular_subspace_with_layout, resolve_checkpoint_layout,
    stream_exact_safetensor_2d_chunks_f64, QwenAttentionLayerWeights, ResolvedCheckpointLayout,
};
use crate::numerics::checkpoint::qwen_config::select_anti_echo_slice;
pub use crate::numerics::checkpoint::qwen_config::{
    is_qwen35_hybrid_model_type, is_qwen3_dense_model_type, CheckpointGeometryOptions,
    ExtractedAntiEchoSlice, LayerExtractionScope, Qwen35CheckpointConfig, QwenCheckpointConfig,
    QWEN35_NATURAL_TOKENIZER_LEN, QWEN3_NATURAL_TOKENIZER_LEN, QWEN3_VOCAB_SIZE,
};
pub use crate::numerics::checkpoint::tool_tokens::{
    compute_qwen3_fim_rows_sha256, verify_qwen3_tool_and_stop_tokens, QwenToolTokenWitness,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{effective_rmsnorm_scale, l2_norm};
use crate::solvers::deltanet::scrub::DeltaNetGateLayer;
use portia_core::{LayerAttentionKind, Mode, OutputHeadBinding, QueryLayout};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Complete weight-space geometry extracted in pure Rust from a `Qwen3` or `Qwen3.5` `.safetensors` checkpoint.
#[derive(Debug, Clone)]
pub struct ExtractedCompilerWeightGeometry {
    pub config: Qwen35CheckpointConfig,
    pub layout: ResolvedCheckpointLayout,
    pub output_head_binding: OutputHeadBinding,
    pub d_model: usize,
    pub base_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_rows: usize,
    pub tokenizer_len: usize,
    pub resolved_router_layer: usize,
    /// Raw final RMSNorm weight vector `w` (`s = w` on `DirectWeight`, `s = 1.0 + w` on `OnePlusOffset`).
    pub norm_weight: Vec<f64>,
    /// Raw `{layer_prefix}.{resolved_router_layer}.post_attention_layernorm.weight` (`w`).
    pub target_post_attention_layernorm_weight: Vec<f64>,
    /// Effective final RMSNorm scale (`w` on `Qwen3`, `1.0 + w` on `Qwen3.5`).
    pub final_norm_scale: Vec<f64>,
    pub mean_natural_token_norm: f64,
    pub w_u_top_basis: OrthonormalSubspace,
    /// `[rank, d_model]` orthonormal right singular vectors of `W_U * diag(final_norm_scale)`.
    pub vocab_top_k_eigvecs: Vec<Vec<f64>>,
    pub named_token_unembeddings: BTreeMap<String, Vec<f64>>,
    pub protected_sql_embeddings: Vec<Vec<f64>>,
    pub downstream_mlp: Option<DownstreamSwigluBlock>,
    pub downstream_anti_echo_slice: Option<ExtractedAntiEchoSlice>,
    pub gqa_layers: BTreeMap<usize, GqaPointerLayer>,
    pub qwen_attention_layers: BTreeMap<usize, QwenAttentionLayerWeights>,
    pub deltanet_layers: BTreeMap<usize, DeltaNetGateLayer>,
}

impl ExtractedCompilerWeightGeometry {
    /// Materialize [`ModelGeometryTables`] directly without JSON round-trips.
    #[must_use]
    pub fn to_model_geometry_tables(
        &self,
        model_id: impl Into<String>,
        widened_slot_capacity: usize,
    ) -> ModelGeometryTables {
        let mut downstream_mlps = BTreeMap::new();
        if let Some(ref block) = self.downstream_mlp {
            downstream_mlps.insert(block.layer_idx, block.clone());
        }
        ModelGeometryTables {
            model_id: model_id.into(),
            base_intermediate_size: self.base_intermediate_size,
            widened_slot_capacity: widened_slot_capacity.max(2),
            w_u_top_basis: (self.w_u_top_basis.rank() > 0).then(|| self.w_u_top_basis.clone()),
            downstream_mlps,
            gqa_layers: self.gqa_layers.clone(),
            deltanet_layers: self.deltanet_layers.clone(),
        }
    }
}

pub(crate) fn mode_readout_starters(checkpoint_dir: &Path, vocab_rows: usize) -> Result<BTreeMap<Mode, u32>, V2CompilerError> {
    // Tensor-only geometry can still be extracted for non-lexical circuits.
    // A mode-named row always comes from the actual checkpoint encoding.
    let tokenizer_path = checkpoint_dir.join("tokenizer.json");
    if !tokenizer_path.try_exists().map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))? {
        return Ok(BTreeMap::new());
    }
    let tokenizer = portia_arch::bpe_encoder::HfPlainBpeEncoder::from_file(&tokenizer_path)
        .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
    checked_mode_starters(|text| {
        let ids = tokenizer.encode_checkpoint_wire(text)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        if tokenizer.decode_checkpoint_wire(&ids)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))? != text
        {
            return Err(V2CompilerError::WireIntegrity(format!("router text {text:?} does not round-trip")));
        }
        Ok(ids)
    }, vocab_rows)
}

fn checked_mode_starters(
    encode: impl Fn(&str) -> Result<Vec<u32>, V2CompilerError>, vocab_rows: usize,
) -> Result<BTreeMap<Mode, u32>, V2CompilerError> {
    let bracket = encode("]")?;
    let [close] = bracket.as_slice() else {
        return Err(V2CompilerError::WireIntegrity("mode closing bracket must be exactly one BPE".to_owned()));
    };
    if *close as usize >= vocab_rows {
        return Err(V2CompilerError::WireIntegrity("mode closing bracket exceeds the output head".to_owned()));
    }
    let mut seen = BTreeSet::new();
    Mode::ALL.into_iter().map(|mode| {
        let label = format!(" {}", mode.as_str());
        let ids = encode(&label)?;
        let [id] = ids.as_slice() else {
            return Err(V2CompilerError::WireIntegrity(format!("{mode:?} label {label:?} must be exactly one BPE")));
        };
        if id == close || *id as usize >= vocab_rows || !seen.insert(*id) {
            return Err(V2CompilerError::WireIntegrity(format!("{mode:?} starter {id} is not a distinct output-head row")));
        }
        if encode(&format!("{label}]"))? != [*id, *close] {
            return Err(V2CompilerError::WireIntegrity(format!("{mode:?} label merges with its closing bracket")));
        }
        Ok((mode, *id))
    }).collect()
}

/// Read natural mode starters and selected token rows from the actual bound output head.
pub(crate) fn named_readout_rows(
    checkpoint_dir: &Path,
    layout: &ResolvedCheckpointLayout,
    mode_starters: &BTreeMap<Mode, u32>,
    vocab_rows: usize,
    token_ids: &[u32],
) -> Result<BTreeMap<String, Vec<f64>>, V2CompilerError> {
    let tid_rows_usize: Vec<usize> = mode_starters.values().chain(token_ids).copied()
        .map(|id| id as usize).filter(|&id| id < vocab_rows).collect();
    let loaded_wu_rows = load_exact_selective_bf16_rows(
        checkpoint_dir,
        &layout.output_head_tensor_key,
        &tid_rows_usize,
    )?;
    let mut named_token_unembeddings = BTreeMap::new();
    for (tid, row) in &loaded_wu_rows {
        named_token_unembeddings.insert(tid.to_string(), row.clone());
    }
    for (mode, &tid) in mode_starters {
        if let Some(row) = loaded_wu_rows.get(&(tid as usize)) {
            named_token_unembeddings.insert(mode.as_str().to_owned(), row.clone());
        }
    }

    Ok(named_token_unembeddings)
}

/// Extract complete Qwen3.5 compiler weight geometry directly from `.safetensors` + `config.json`.
pub fn extract_compiler_weight_geometry_from_checkpoint(
    checkpoint_dir: &Path,
    target_layer: Option<usize>,
    named_token_ids: &[u32],
) -> Result<ExtractedCompilerWeightGeometry, V2CompilerError> {
    extract_compiler_weight_geometry_with_options(
        checkpoint_dir,
        &CheckpointGeometryOptions::new(target_layer, named_token_ids),
    )
}

/// Extract Qwen3 or Qwen3.5 compiler weight geometry with explicit [`CheckpointGeometryOptions`].
pub fn extract_compiler_weight_geometry_with_options(
    checkpoint_dir: &Path,
    opts: &CheckpointGeometryOptions<'_>,
) -> Result<ExtractedCompilerWeightGeometry, V2CompilerError> {
    let config = Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint_dir)?;
    let layout = resolve_checkpoint_layout(checkpoint_dir, &config)?;
    let output_head_binding = layout.output_head_binding;
    let d = config.d_model;
    let base_intermediate_size = config.base_intermediate_size;
    let num_hidden_layers = config.num_hidden_layers;
    let resolved_router_layer = config.resolve_router_layer(opts.target_layer)?;

    let (norm_shape, norm_weight) =
        load_exact_safetensor_f64(checkpoint_dir, &layout.final_norm_tensor_key)?;
    if norm_shape != [d] {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(norm.weight)",
            expected: d,
            actual: norm_shape.first().copied().unwrap_or(0),
        });
    }
    let target_post_attn_key = format!(
        "{}.{resolved_router_layer}.post_attention_layernorm.weight",
        layout.layer_prefix
    );
    let (target_post_attn_shape, target_post_attention_layernorm_weight) =
        load_exact_safetensor_f64(checkpoint_dir, &target_post_attn_key)?;
    if target_post_attn_shape != [d] {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(target.post_attention_layernorm.weight)",
            expected: d,
            actual: target_post_attn_shape.first().copied().unwrap_or(0),
        });
    }
    let final_norm_scale = effective_rmsnorm_scale(config.rmsnorm_convention, &norm_weight);

    let (vocab_rows, wu_cols) =
        inspect_exact_safetensor_matrix_2d_shape(checkpoint_dir, &layout.output_head_tensor_key)?;
    if wu_cols != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(output_head)",
            expected: d,
            actual: wu_cols,
        });
    }
    let tokenizer_len = config.natural_tokenizer_len(vocab_rows);

    let mut norm_sum = 0.0_f64;
    let (emb_rows_read, emb_cols) = stream_exact_safetensor_2d_chunks_f64(
        checkpoint_dir,
        &layout.embed_tensor_key,
        Some(tokenizer_len),
        2048,
        |_start, _m, ncols, flat| {
            for row in flat.chunks_exact(ncols) {
                norm_sum += l2_norm(row);
            }
            Ok(())
        },
    )?;
    if emb_cols != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(embed_tokens)",
            expected: d,
            actual: emb_cols,
        });
    }
    let mean_natural_token_norm = norm_sum / (emb_rows_read.max(1) as f64);

    let eff_wu_rank = if d > 16 {
        opts.wu_top_k.min(d - 16).min(vocab_rows)
    } else {
        opts.wu_top_k.min(d).min(vocab_rows)
    };
    let w_u_top_basis = load_w_u_top_singular_subspace_with_layout(
        checkpoint_dir,
        eff_wu_rank,
        &layout,
        config.rmsnorm_convention,
    )?;
    let vocab_top_k_eigvecs: Vec<Vec<f64>> = (0..w_u_top_basis.rank())
        .map(|k| w_u_top_basis.basis_col(k).to_vec())
        .collect();

    let mode_starters = mode_readout_starters(checkpoint_dir, vocab_rows)?;
    let mut valid_req_tids = Vec::new();
    for &id in mode_starters.values().chain(opts.named_token_ids) {
        if (id as usize) < vocab_rows && !valid_req_tids.contains(&id) {
            valid_req_tids.push(id);
        }
    }
    let named_token_unembeddings = named_readout_rows(checkpoint_dir, &layout, &mode_starters, vocab_rows, opts.named_token_ids)?;

    let valid_prot: Vec<usize> = opts
        .protected_token_ids
        .iter()
        .map(|&t| t as usize)
        .filter(|&t| t < vocab_rows)
        .collect();
    let protected_sql_embeddings = if valid_prot.is_empty() {
        Vec::new()
    } else {
        let prot_map = load_exact_selective_bf16_rows(
            checkpoint_dir,
            &layout.embed_tensor_key,
            &valid_prot,
        )?;
        valid_prot
            .iter()
            .filter_map(|r| prot_map.get(r).cloned())
            .collect()
    };

    let anti_layer = resolved_router_layer + 1;
    let downstream_mlp = if num_hidden_layers >= 2 && anti_layer < num_hidden_layers {
        Some(load_downstream_swiglu_block_with_convention(
            checkpoint_dir,
            &layout.layer_prefix,
            anti_layer,
            config.rmsnorm_convention,
        )?)
    } else {
        None
    };
    let downstream_anti_echo_slice = downstream_mlp.as_ref().and_then(|blk| {
        select_anti_echo_slice(
            blk,
            &valid_req_tids,
            &named_token_unembeddings,
            &final_norm_scale,
            opts.anti_echo_neurons_per_token,
            config.rmsnorm_convention,
        )
    });

    let mut gqa_layers = BTreeMap::new();
    let mut qwen_attention_layers = BTreeMap::new();
    let mut deltanet_layers = BTreeMap::new();
    let has_typed_schedule = config.layer_schedule.len() == num_hidden_layers;
    let start_layer = usize::from(!config.is_qwen3_dense());

    match &opts.gqa_layers {
        LayerExtractionScope::None => {}
        LayerExtractionScope::Explicit(explicit_gqa) => {
            for &l in explicit_gqa {
                qwen_attention_layers.insert(
                    l,
                    load_qwen_attention_layer(checkpoint_dir, l, &config, &layout)?,
                );
                if config.query_layout == QueryLayout::InterleavedOutputGate {
                    gqa_layers.insert(
                        l,
                        load_qwen35_gqa_pointer_layer(
                            checkpoint_dir,
                            l,
                            config.partial_rotary_factor,
                        )?,
                    );
                }
            }
        }
        LayerExtractionScope::AllScheduleLayers => {
            if has_typed_schedule {
                for l in start_layer..num_hidden_layers {
                    if config.layer_schedule[l] == LayerAttentionKind::FullGqa {
                        qwen_attention_layers.insert(
                            l,
                            load_qwen_attention_layer(checkpoint_dir, l, &config, &layout)?,
                        );
                        if config.query_layout == QueryLayout::InterleavedOutputGate {
                            gqa_layers.insert(
                                l,
                                load_qwen35_gqa_pointer_layer(
                                    checkpoint_dir,
                                    l,
                                    config.partial_rotary_factor,
                                )?,
                            );
                        }
                    }
                }
            } else {
                for l in start_layer..num_hidden_layers {
                    let q_key = format!("{}.{l}.self_attn.q_proj.weight", layout.layer_prefix);
                    if load_optional_safetensor_f64(checkpoint_dir, &q_key)?.is_some() {
                        qwen_attention_layers.insert(
                            l,
                            load_qwen_attention_layer(checkpoint_dir, l, &config, &layout)?,
                        );
                        if config.query_layout == QueryLayout::InterleavedOutputGate {
                            gqa_layers.insert(
                                l,
                                load_qwen35_gqa_pointer_layer(
                                    checkpoint_dir,
                                    l,
                                    config.partial_rotary_factor,
                                )?,
                            );
                        }
                    }
                }
            }
        }
    }

    match &opts.deltanet_layers {
        LayerExtractionScope::None => {}
        LayerExtractionScope::Explicit(explicit_dn) => {
            for &l in explicit_dn {
                deltanet_layers.insert(l, load_qwen35_deltanet_layer(checkpoint_dir, l)?);
            }
        }
        LayerExtractionScope::AllScheduleLayers => {
            if has_typed_schedule {
                for l in start_layer..num_hidden_layers {
                    if config.layer_schedule[l] == LayerAttentionKind::GatedDeltaNet {
                        deltanet_layers.insert(l, load_qwen35_deltanet_layer(checkpoint_dir, l)?);
                    }
                }
            } else if !config.is_qwen3_dense() {
                for l in start_layer..num_hidden_layers {
                    let a_key =
                        format!("{}.{l}.linear_attn.in_proj_a.weight", layout.layer_prefix);
                    if load_optional_safetensor_f64(checkpoint_dir, &a_key)?.is_some() {
                        deltanet_layers.insert(l, load_qwen35_deltanet_layer(checkpoint_dir, l)?);
                    }
                }
            }
        }
    }

    Ok(ExtractedCompilerWeightGeometry {
        config,
        layout,
        output_head_binding,
        d_model: d,
        base_intermediate_size,
        num_hidden_layers,
        vocab_rows,
        tokenizer_len,
        resolved_router_layer,
        norm_weight,
        target_post_attention_layernorm_weight,
        final_norm_scale,
        mean_natural_token_norm,
        w_u_top_basis,
        vocab_top_k_eigvecs,
        named_token_unembeddings,
        protected_sql_embeddings,
        downstream_mlp,
        downstream_anti_echo_slice,
        gqa_layers,
        qwen_attention_layers,
        deltanet_layers,
    })
}

#[cfg(test)]
mod mode_starter_tests {
    use super::*;

    #[test]
    fn mode_starters_require_six_distinct_single_bpes_and_a_separate_bracket() {
        let encode = |text: &str| -> Vec<u32> {
            if text == "]" { return vec![1]; }
            let (label, closed) = text.strip_suffix(']').map_or((text, false), |label| (label, true));
            let mode = Mode::parse_flexible(label.strip_prefix(' ').unwrap()).unwrap();
            let id = 2 + mode as u32;
            if closed { vec![id, 1] } else { vec![id] }
        };
        let starters = checked_mode_starters(|text| Ok(encode(text)), 8).unwrap();
        assert_eq!(starters.len(), 6);
        assert_eq!(starters[&Mode::Abstain], 7);
        let result = |bad_text, replacement: Vec<u32>| {
            checked_mode_starters(|text| Ok(if text == bad_text { replacement.clone() } else { encode(text) }), 8)
        };
        assert!(result(" Probe", vec![2, 3]).is_err());
        assert!(result(" Hold]", vec![7]).is_err());
        assert!(result(" Ask", vec![3]).is_err());
        assert!(result(" Write", vec![99]).is_err());
        assert!(result("]", vec![1, 2]).is_err());
        assert!(result("]", vec![99]).is_err());
        assert!(result(" Result", vec![]).is_err());
    }
}
