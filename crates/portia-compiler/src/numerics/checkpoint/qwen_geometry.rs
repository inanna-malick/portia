//! Pure-Rust Qwen3.5 Compiler Weight-Geometry Extractor (`numerics::qwen_checkpoint`),
//! replacing `portia_qwen_stdio_worker.py::extract_compiler_weight_geometry`.

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::lowering::ModelGeometryTables;
use crate::numerics::checkpoint::qwen_config::select_anti_echo_slice;
pub use crate::numerics::checkpoint::qwen_config::{
    CheckpointGeometryOptions, ExtractedAntiEchoSlice, LayerExtractionScope, Qwen35CheckpointConfig,
    QWEN35_NATURAL_TOKENIZER_LEN,
};
use crate::numerics::checkpoint::io::{
    inspect_safetensor_matrix_2d_shape, load_optional_safetensor_f64, load_qwen35_deltanet_layer,
    load_qwen35_downstream_swiglu_block, load_qwen35_gqa_pointer_layer, load_safetensor_f64,
    load_selective_bf16_rows, load_w_u_top_singular_subspace, stream_safetensor_2d_chunks_f64,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{l2_norm, qwen35_rmsnorm_1p_scale};
use crate::solvers::deltanet::scrub::DeltaNetGateLayer;
use portia_core::Mode;
use std::collections::BTreeMap;
use std::path::Path;

/// Complete weight-space geometry extracted in pure Rust from a Qwen3.5 `.safetensors` checkpoint.
#[derive(Debug, Clone)]
pub struct ExtractedCompilerWeightGeometry {
    pub config: Qwen35CheckpointConfig,
    pub d_model: usize,
    pub base_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_rows: usize,
    pub tokenizer_len: usize,
    pub resolved_router_layer: usize,
    /// Raw `model.language_model.norm.weight` (`w`, before `1.0 + w`).
    pub norm_weight: Vec<f64>,
    /// Raw `model.language_model.layers.{resolved_router_layer}.post_attention_layernorm.weight` (`w`, before `1.0 + w`).
    pub target_post_attention_layernorm_weight: Vec<f64>,
    /// Effective final RMSNorm scale `1.0 + norm_weight`.
    pub final_norm_scale: Vec<f64>,
    pub mean_natural_token_norm: f64,
    pub w_u_top_basis: OrthonormalSubspace,
    /// `[rank, d_model]` orthonormal right singular vectors of `W_U * diag(1 + norm_weight)`.
    pub vocab_top_k_eigvecs: Vec<Vec<f64>>,
    pub named_token_unembeddings: BTreeMap<String, Vec<f64>>,
    pub protected_sql_embeddings: Vec<Vec<f64>>,
    pub downstream_mlp: Option<DownstreamSwigluBlock>,
    pub downstream_anti_echo_slice: Option<ExtractedAntiEchoSlice>,
    pub gqa_layers: BTreeMap<usize, GqaPointerLayer>,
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

/// Extract Qwen3.5 compiler weight geometry with explicit [`CheckpointGeometryOptions`].
pub fn extract_compiler_weight_geometry_with_options(
    checkpoint_dir: &Path,
    opts: &CheckpointGeometryOptions<'_>,
) -> Result<ExtractedCompilerWeightGeometry, V2CompilerError> {
    let config = Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint_dir)?;
    let d = config.d_model;
    let base_intermediate_size = config.base_intermediate_size;
    let num_hidden_layers = config.num_hidden_layers;
    let resolved_router_layer = config.resolve_router_layer(opts.target_layer)?;

    let (norm_shape, norm_weight) =
        load_safetensor_f64(checkpoint_dir, "model.language_model.norm.weight")?;
    if norm_shape != [d] {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(norm.weight)",
            expected: d,
            actual: norm_shape.first().copied().unwrap_or(0),
        });
    }
    let target_post_attn_key = format!(
        "model.language_model.layers.{resolved_router_layer}.post_attention_layernorm.weight"
    );
    let (target_post_attn_shape, target_post_attention_layernorm_weight) =
        load_safetensor_f64(checkpoint_dir, &target_post_attn_key)?;
    if target_post_attn_shape != [d] {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(target.post_attention_layernorm.weight)",
            expected: d,
            actual: target_post_attn_shape.first().copied().unwrap_or(0),
        });
    }
    let final_norm_scale = qwen35_rmsnorm_1p_scale(&norm_weight);

    let (vocab_rows, wu_cols) =
        inspect_safetensor_matrix_2d_shape(checkpoint_dir, "lm_head.weight")?;
    if wu_cols != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "extract_compiler_weight_geometry(lm_head.weight)",
            expected: d,
            actual: wu_cols,
        });
    }
    let tokenizer_len = vocab_rows.min(QWEN35_NATURAL_TOKENIZER_LEN);

    let mut norm_sum = 0.0_f64;
    let (emb_rows_read, emb_cols) = stream_safetensor_2d_chunks_f64(
        checkpoint_dir,
        "model.language_model.embed_tokens.weight",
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
    let w_u_top_basis = load_w_u_top_singular_subspace(checkpoint_dir, eff_wu_rank)?;
    let vocab_top_k_eigvecs: Vec<Vec<f64>> = (0..w_u_top_basis.rank())
        .map(|k| w_u_top_basis.basis_col(k).to_vec())
        .collect();

    let mut valid_req_tids: Vec<u32> = Vec::new();
    for tid in Mode::ALL
        .into_iter()
        .map(Mode::qwen35_first_token_id)
        .chain(opts.named_token_ids.iter().copied())
    {
        if (tid as usize) < vocab_rows && !valid_req_tids.contains(&tid) {
            valid_req_tids.push(tid);
        }
    }
    let tid_rows_usize: Vec<usize> = valid_req_tids.iter().map(|&t| t as usize).collect();
    let loaded_wu_rows = load_selective_bf16_rows(checkpoint_dir, "lm_head.weight", &tid_rows_usize)?;
    let mut named_token_unembeddings = BTreeMap::new();
    for &tid in &valid_req_tids {
        if let Some(row) = loaded_wu_rows.get(&(tid as usize)) {
            named_token_unembeddings.insert(tid.to_string(), row.clone());
        }
    }
    for mode in Mode::ALL {
        let tid = mode.qwen35_first_token_id() as usize;
        if let Some(row) = loaded_wu_rows.get(&tid) {
            named_token_unembeddings.insert(format!("{mode:?}"), row.clone());
        }
    }

    let valid_prot: Vec<usize> = opts
        .protected_token_ids
        .iter()
        .map(|&t| t as usize)
        .filter(|&t| t < vocab_rows)
        .collect();
    let protected_sql_embeddings = if valid_prot.is_empty() {
        Vec::new()
    } else {
        let prot_map = load_selective_bf16_rows(
            checkpoint_dir,
            "model.language_model.embed_tokens.weight",
            &valid_prot,
        )?;
        valid_prot
            .iter()
            .filter_map(|r| prot_map.get(r).cloned())
            .collect()
    };

    let anti_layer = resolved_router_layer + 1;
    let downstream_mlp = if num_hidden_layers >= 2 && anti_layer < num_hidden_layers {
        Some(load_qwen35_downstream_swiglu_block(checkpoint_dir, anti_layer)?)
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
        )
    });

    let mut gqa_layers = BTreeMap::new();
    let mut deltanet_layers = BTreeMap::new();
    let has_typed_schedule = config.layer_types.len() == num_hidden_layers;
    match &opts.gqa_layers {
        LayerExtractionScope::None => {}
        LayerExtractionScope::Explicit(explicit_gqa) => {
            for &l in explicit_gqa {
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
        LayerExtractionScope::AllScheduleLayers => {
            if has_typed_schedule {
                for l in 1..num_hidden_layers {
                    if config.layer_types[l] == "full_attention" {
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
            } else {
                for l in 1..num_hidden_layers {
                    let q_key = format!("model.language_model.layers.{l}.self_attn.q_proj.weight");
                    if load_optional_safetensor_f64(checkpoint_dir, &q_key)?.is_some() {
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

    match &opts.deltanet_layers {
        LayerExtractionScope::None => {}
        LayerExtractionScope::Explicit(explicit_dn) => {
            for &l in explicit_dn {
                deltanet_layers.insert(l, load_qwen35_deltanet_layer(checkpoint_dir, l)?);
            }
        }
        LayerExtractionScope::AllScheduleLayers => {
            if has_typed_schedule {
                for l in 1..num_hidden_layers {
                    if config.layer_types[l] == "linear_attention" {
                        deltanet_layers.insert(l, load_qwen35_deltanet_layer(checkpoint_dir, l)?);
                    }
                }
            } else {
                for l in 1..num_hidden_layers {
                    let a_key =
                        format!("model.language_model.layers.{l}.linear_attn.in_proj_a.weight");
                    if load_optional_safetensor_f64(checkpoint_dir, &a_key)?.is_some() {
                        deltanet_layers.insert(l, load_qwen35_deltanet_layer(checkpoint_dir, l)?);
                    }
                }
            }
        }
    }

    Ok(ExtractedCompilerWeightGeometry {
        config,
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
        deltanet_layers,
    })
}
