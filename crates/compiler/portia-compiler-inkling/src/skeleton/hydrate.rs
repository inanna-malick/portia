use super::*;

use portia_arch::inkling::d1_bundle::hydrated::decode_tensor_f64;

fn decode_i32_token_ids(
    view: &TensorView<'_>,
    context: &'static str,
) -> Result<Vec<u32>, InklingCompilerError> {
    if view.dtype() != Dtype::I32 || view.shape().len() != 1 {
        return Err(InklingCompilerError::InvalidSpec {
            context,
            reason: format!(
                "expected 1D I32 token_ids tensor, got {:?} {:?}",
                view.dtype(),
                view.shape()
            ),
        });
    }
    let mut out = Vec::with_capacity(view.shape()[0]);
    for chunk in view.data().chunks_exact(4) {
        let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v < 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!("negative token_id {v}"),
            });
        }
        out.push(v as u32);
    }
    Ok(out)
}

/// Hydrated `Inkling2Loop` skeleton loaded via zero-copy `safetensors` `mmap` for `< 0.2s` CPU surgery simulation.
#[derive(Debug, Clone)]
pub struct HydratedInklingSkeleton {
    pub config: InklingCheckpointConfig,
    pub topology: RecurrentLoopTopology,
    pub reader_query_bank: InklingReaderQueryBank,
    pub post_attn_sconv: BTreeMap<usize, ShortConvWeights>,
    pub post_mlp_sconv: BTreeMap<usize, ShortConvWeights>,
    pub routers: BTreeMap<usize, (StateMatrix, Vec<f64>)>,
    pub final_norm_weight: Vec<f64>,
    pub final_input_norm_weight: Option<Vec<f64>>,
    pub embed_norm_weight: Vec<f64>,
    pub post_attn_norm_weights: BTreeMap<usize, Vec<f64>>,
    pub vocab_metadata: SkeletonVocabMetadata,
    pub special_token_ids: Vec<u32>,
    pub special_embed_rows: Option<StateMatrix>,
    pub special_lm_head_rows: Option<StateMatrix>,
    pub lexical_token_ids: Vec<u32>,
    pub lexical_embed_rows: Option<StateMatrix>,
    pub lexical_lm_head_rows: Option<StateMatrix>,
    pub l23_sink_proj: Option<StateMatrix>,
    pub l23_o_gate_proj: Option<StateMatrix>,
}

impl HydratedInklingSkeleton {
    /// Mmap-open `inkling_skeleton.safetensors`, validate `schema_version == "portia-inkling-skeleton-v1"`,
    /// and hydrate `InklingReaderQueryBank`, all `48` `ShortConvWeights`, all `24` `TopKRouter` tables,
    /// `embed_norm.weight`, and sparse `vocab.{special,lexical}_*` rows in `fp64`.
    pub fn from_safetensors_path(skeleton_path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(skeleton_path)
            .map_err(|e| skel_io_err(skeleton_path, format!("opening skeleton: {e}")))?;
        // SAFETY: Read-only file mapping of an immutable `.safetensors` skeleton file; `st` borrows `mmap` strictly within this scope.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| skel_io_err(skeleton_path, format!("mmap skeleton: {e}")))?;

        let (_, hdr_meta) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| skel_io_err(skeleton_path, format!("reading skeleton metadata: {e}")))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| skel_io_err(skeleton_path, format!("deserializing skeleton: {e}")))?;

        let meta_map = hdr_meta.metadata().as_ref();
        match meta_map.and_then(|m| m.get("schema_version")).map(String::as_str) {
            Some(PORTIA_INKLING_SKELETON_SCHEMA_V1) => {}
            other => {
                return Err(skel_io_err(
                    skeleton_path,
                    format!(
                        "invalid or missing skeleton schema_version {other:?} (expected {PORTIA_INKLING_SKELETON_SCHEMA_V1:?})"
                    ),
                ));
            }
        }
        let mut config = if let Some(cfg_str) = meta_map.and_then(|m| m.get("config_json")) {
            serde_json::from_str::<InklingCheckpointConfig>(cfg_str).map_err(|e| {
                skel_io_err(skeleton_path, format!("parsing skeleton config_json: {e}"))
            })?
        } else {
            InklingCheckpointConfig::default()
        };
        let vocab_metadata =
            if let Some(vm_str) = meta_map.and_then(|m| m.get("vocab_metadata_json")) {
                serde_json::from_str::<SkeletonVocabMetadata>(vm_str).map_err(|e| {
                    skel_io_err(
                        skeleton_path,
                        format!("parsing skeleton vocab_metadata_json: {e}"),
                    )
                })?
            } else {
                SkeletonVocabMetadata::default()
            };

        let mut canonical_views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (raw_name, view) in st.tensors() {
            if let Some(canon) = canonicalize_skeleton_tensor_key(&raw_name) {
                canonical_views.entry(canon).or_insert(view);
            }
        }

        let fin_q_view = canonical_views
            .get("model.final_input.query")
            .ok_or_else(|| skel_io_err(skeleton_path, "missing model.final_input.query"))?;
        let (fin_shape, fin_vals) =
            decode_tensor_f64(fin_q_view, "HydratedInklingSkeleton::final_input_query")?;
        let d = match fin_shape.as_slice() {
            [d_len] => *d_len,
            [1, d_len] => *d_len,
            other => {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "HydratedInklingSkeleton::final_input_query",
                    reason: format!("expected [d] or [1, d], got {other:?}"),
                });
            }
        };
        config.hidden_size = d;
        let topology = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let total_layers = topology.total_physical_layers();
        config.num_hidden_layers = total_layers;

        let final_input_query =
            StateMatrix::try_new("skeleton::final_input_query", 1, d, fin_vals)?;

        let mut attention_input_queries = BTreeMap::new();
        let mut mlp_input_queries = BTreeMap::new();
        let mut post_attn_sconv = BTreeMap::new();
        let mut post_mlp_sconv = BTreeMap::new();
        let mut routers = BTreeMap::new();
        let mut post_attn_norm_weights = BTreeMap::new();

        for l in 0..total_layers {
            if l > 0 {
                let aq_key = format!("model.layers.{l}.attention_input.query");
                let aq_view = canonical_views
                    .get(&aq_key)
                    .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {aq_key}")))?;
                let (aq_shape, aq_vals) =
                    decode_tensor_f64(aq_view, "HydratedInklingSkeleton::attention_input_query")?;
                let q_rows = match aq_shape.as_slice() {
                    [cols] if *cols == d => 1usize,
                    [rows, cols] if *cols == d => *rows,
                    other => {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "HydratedInklingSkeleton::attention_input_query",
                            reason: format!("{aq_key} shape {other:?} incompatible with d={d}"),
                        });
                    }
                };
                attention_input_queries.insert(
                    l,
                    StateMatrix::try_new("skeleton::attention_input_query", q_rows, d, aq_vals)?,
                );
            }

            let mq_key = format!("model.layers.{l}.mlp_input.query");
            let mq_view = canonical_views
                .get(&mq_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {mq_key}")))?;
            let (mq_shape, mq_vals) =
                decode_tensor_f64(mq_view, "HydratedInklingSkeleton::mlp_input_query")?;
            match mq_shape.as_slice() {
                [cols] if *cols == d => {}
                [1, cols] if *cols == d => {}
                other => {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "HydratedInklingSkeleton::mlp_input_query",
                        reason: format!("{mq_key} shape {other:?} incompatible with d={d}"),
                    });
                }
            }
            mlp_input_queries.insert(
                l,
                StateMatrix::try_new("skeleton::mlp_input_query", 1, d, mq_vals)?,
            );

            // Hydrate both `post_attention_convolution` and `post_mlp_convolution` (`48` total):
            let pa_sc_key = format!("model.layers.{l}.post_attention_convolution.conv1d.weight");
            if let Some(pa_view) = canonical_views.get(&pa_sc_key) {
                let (sc_shape, sc_vals) =
                    decode_tensor_f64(pa_view, "HydratedInklingSkeleton::post_attn_sconv")?;
                if sc_vals.len() != d * SCONV_KERNEL_SIZE {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::post_attn_sconv",
                        expected: d * SCONV_KERNEL_SIZE,
                        actual: sc_vals.len(),
                    });
                }
                let _ = sc_shape;
                let kmat =
                    StateMatrix::try_new("skeleton::post_attn_sconv", d, SCONV_KERNEL_SIZE, sc_vals)?;
                post_attn_sconv.insert(l, ShortConvWeights::from_kernel_d_by_4(&kmat)?);
            }

            let pm_sc_key = format!("model.layers.{l}.post_mlp_convolution.conv1d.weight");
            let pm_view = canonical_views
                .get(&pm_sc_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {pm_sc_key}")))?;
            let (_, pm_vals) =
                decode_tensor_f64(pm_view, "HydratedInklingSkeleton::post_mlp_sconv")?;
            if pm_vals.len() != d * SCONV_KERNEL_SIZE {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedInklingSkeleton::post_mlp_sconv",
                    expected: d * SCONV_KERNEL_SIZE,
                    actual: pm_vals.len(),
                });
            }
            let pm_mat =
                StateMatrix::try_new("skeleton::post_mlp_sconv", d, SCONV_KERNEL_SIZE, pm_vals)?;
            post_mlp_sconv.insert(l, ShortConvWeights::from_kernel_d_by_4(&pm_mat)?);

            // Hydrate router `(mlp.gate.weight, e_score_correction_bias)`:
            let rw_key = format!("model.layers.{l}.mlp.gate.weight");
            let rb_key = format!("model.layers.{l}.mlp.gate.e_score_correction_bias");
            let rw_view = canonical_views
                .get(&rw_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {rw_key}")))?;
            let rb_view = canonical_views
                .get(&rb_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {rb_key}")))?;
            let (rw_shape, rw_vals) =
                decode_tensor_f64(rw_view, "HydratedInklingSkeleton::router_weight")?;
            let (rb_shape, rb_vals) =
                decode_tensor_f64(rb_view, "HydratedInklingSkeleton::router_bias")?;
            let [e_cnt, rw_cols] = rw_shape.as_slice() else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "HydratedInklingSkeleton::router_weight",
                    reason: format!("{rw_key} expected 2D [E, d], got {rw_shape:?}"),
                });
            };
            if *rw_cols != d || rb_shape.as_slice() != [*e_cnt] {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedInklingSkeleton::router",
                    expected: *e_cnt * d,
                    actual: rb_vals.len() * *rw_cols,
                });
            }
            config.n_routed_experts = *e_cnt;
            if config.top_k_experts > *e_cnt {
                config.top_k_experts = (*e_cnt).clamp(1, 2);
            }
            let rw_mat = StateMatrix::try_new("skeleton::router_weight", *e_cnt, d, rw_vals)?;
            routers.insert(l, (rw_mat, rb_vals));

            let pan_key = format!("model.layers.{l}.post_attention_layernorm.weight");
            if let Some(pan_view) = canonical_views.get(&pan_key) {
                let (_, pan_vals) =
                    decode_tensor_f64(pan_view, "HydratedInklingSkeleton::post_attn_norm")?;
                if pan_vals.len() == d {
                    post_attn_norm_weights.insert(l, pan_vals);
                }
            }
        }

        let message_input_queries =
            if let Some(mq_view) = canonical_views.get("model.message_input.query") {
                let (m_shape, m_vals) =
                    decode_tensor_f64(mq_view, "HydratedInklingSkeleton::message_input_query")?;
                if m_shape.last().copied() != Some(d) || m_vals.is_empty() {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::message_input_query",
                        expected: d,
                        actual: m_shape.last().copied().unwrap_or(0),
                    });
                }
                let q_rows = m_vals.len() / d;
                Some(StateMatrix::try_new(
                    "skeleton::message_input_query",
                    q_rows,
                    d,
                    m_vals,
                )?)
            } else {
                None
            };

        let final_norm_weight = if let Some(fn_view) = canonical_views.get("model.norm.weight") {
            let (_, fn_vals) = decode_tensor_f64(fn_view, "HydratedInklingSkeleton::final_norm")?;
            if fn_vals.len() != d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedInklingSkeleton::final_norm",
                    expected: d,
                    actual: fn_vals.len(),
                });
            }
            fn_vals
        } else {
            vec![1.0_f64; d]
        };

        let final_input_norm_weight =
            if let Some(fin_norm_view) = canonical_views.get("model.final_input.norm.weight") {
                let (_, fin_norm_vals) = decode_tensor_f64(
                    fin_norm_view,
                    "HydratedInklingSkeleton::final_input_norm",
                )?;
                if fin_norm_vals.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::final_input_norm",
                        expected: d,
                        actual: fin_norm_vals.len(),
                    });
                }
                Some(fin_norm_vals)
            } else {
                None
            };

        let embed_norm_weight =
            if let Some(en_view) = canonical_views.get("model.embed_tokens.embed_norm.weight") {
                let (_, en_vals) =
                    decode_tensor_f64(en_view, "HydratedInklingSkeleton::embed_norm")?;
                if en_vals.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::embed_norm",
                        expected: d,
                        actual: en_vals.len(),
                    });
                }
                en_vals
            } else {
                vec![1.0_f64; d]
            };

        type HydratedVocabSlice = (Vec<u32>, Option<StateMatrix>, Option<StateMatrix>);
        let load_vocab_slice = |ids_k: &str,
                                emb_k: &str,
                                lm_k: &str,
                                ctx: &'static str|
         -> Result<HydratedVocabSlice, InklingCompilerError> {
            let Ok(ids_view) = st.tensor(ids_k) else {
                return Ok((Vec::new(), None, None));
            };
            let ids = decode_i32_token_ids(&ids_view, ctx)?;
            let emb_mat = if let Ok(ev) = st.tensor(emb_k) {
                let (sh, vals) = decode_tensor_f64(&ev, ctx)?;
                if sh.as_slice() != [ids.len(), d] {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: ctx,
                        expected: ids.len() * d,
                        actual: vals.len(),
                    });
                }
                Some(StateMatrix::try_new(ctx, ids.len(), d, vals)?)
            } else {
                None
            };
            let lm_mat = if let Ok(uv) = st.tensor(lm_k) {
                let (sh, vals) = decode_tensor_f64(&uv, ctx)?;
                if sh.as_slice() != [ids.len(), d] {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: ctx,
                        expected: ids.len() * d,
                        actual: vals.len(),
                    });
                }
                Some(StateMatrix::try_new(ctx, ids.len(), d, vals)?)
            } else {
                None
            };
            Ok((ids, emb_mat, lm_mat))
        };

        let (special_token_ids, special_embed_rows, special_lm_head_rows) = load_vocab_slice(
            "vocab.special_token_ids",
            "vocab.special_embed_rows",
            "vocab.special_lm_head_rows",
            "HydratedInklingSkeleton::vocab_special",
        )?;
        let (lexical_token_ids, lexical_embed_rows, lexical_lm_head_rows) = load_vocab_slice(
            "vocab.lexical_token_ids",
            "vocab.lexical_embed_rows",
            "vocab.lexical_lm_head_rows",
            "HydratedInklingSkeleton::vocab_lexical",
        )?;

        let load_opt_2d =
            |canon_key: &str, ctx: &'static str| -> Result<Option<StateMatrix>, InklingCompilerError> {
                let Some(v) = canonical_views.get(canon_key) else {
                    return Ok(None);
                };
                let (sh, vals) = decode_tensor_f64(v, ctx)?;
                let [rows, cols] = sh.as_slice() else {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: ctx,
                        reason: format!("expected 2D [rows, d], got {sh:?}"),
                    });
                };
                if *cols != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: ctx,
                        expected: d,
                        actual: *cols,
                    });
                }
                Ok(Some(StateMatrix::try_new(ctx, *rows, d, vals)?))
            };
        let l23_sink_proj = load_opt_2d(
            "model.layers.23.self_attn.sink_proj.weight",
            "HydratedInklingSkeleton::l23_sink_proj",
        )?;
        let l23_o_gate_proj = load_opt_2d(
            "model.layers.23.self_attn.o_proj.gate_proj.weight",
            "HydratedInklingSkeleton::l23_o_gate_proj",
        )?;

        let reader_query_bank = InklingReaderQueryBank::try_new(
            topology,
            d,
            attention_input_queries,
            mlp_input_queries,
            final_input_query,
            message_input_queries,
        )?;

        Ok(Self {
            config,
            topology,
            reader_query_bank,
            post_attn_sconv,
            post_mlp_sconv,
            routers,
            final_norm_weight,
            final_input_norm_weight,
            embed_norm_weight,
            post_attn_norm_weights,
            vocab_metadata,
            special_token_ids,
            special_embed_rows,
            special_lm_head_rows,
            lexical_token_ids,
            lexical_embed_rows,
            lexical_lm_head_rows,
            l23_sink_proj,
            l23_o_gate_proj,
        })
    }

    /// Assemble sparse `embed.weight` rows (`lexical` + `special`) keyed by `token_id`.
    #[must_use]
    pub fn sparse_embed_rows(&self) -> BTreeMap<u32, Vec<f64>> {
        let mut map = BTreeMap::new();
        if let Some(ref lex) = self.lexical_embed_rows {
            for (i, &tid) in self.lexical_token_ids.iter().enumerate() {
                if i < lex.nrows() {
                    map.insert(tid, lex.row(i).to_vec());
                }
            }
        }
        if let Some(ref spec) = self.special_embed_rows {
            for (i, &tid) in self.special_token_ids.iter().enumerate() {
                if i < spec.nrows() {
                    map.insert(tid, spec.row(i).to_vec());
                }
            }
        }
        map
    }

    /// Assemble sparse `unembed.weight` / `lm_head.weight` rows (`lexical` + `special`) keyed by `token_id`.
    #[must_use]
    pub fn sparse_unembed_rows(&self) -> BTreeMap<u32, Vec<f64>> {
        let mut map = BTreeMap::new();
        if let Some(ref lex) = self.lexical_lm_head_rows {
            for (i, &tid) in self.lexical_token_ids.iter().enumerate() {
                if i < lex.nrows() {
                    map.insert(tid, lex.row(i).to_vec());
                }
            }
        }
        if let Some(ref spec) = self.special_lm_head_rows {
            for (i, &tid) in self.special_token_ids.iter().enumerate() {
                if i < spec.nrows() {
                    map.insert(tid, spec.row(i).to_vec());
                }
            }
        }
        map
    }

    /// Deterministic fallback tint token IDs per `ExoChannel` drawn from `lexical_token_ids`.
    #[must_use]
    pub fn default_tint_ids_by_channel(&self) -> BTreeMap<ExoChannel, Vec<u32>> {
        let pool: &[u32] = if !self.lexical_token_ids.is_empty() {
            &self.lexical_token_ids
        } else {
            &self.special_token_ids
        };
        let mut out = BTreeMap::new();
        if pool.is_empty() {
            return out;
        }
        for (idx, ch) in ExoChannel::ALL.into_iter().enumerate() {
            let a = pool[(2 * idx) % pool.len()];
            let b = pool[(2 * idx + 1) % pool.len()];
            out.insert(ch, if a == b { vec![a] } else { vec![a, b] });
        }
        out
    }

    /// Deterministic fallback tint token IDs per `ExoRoleEnvelope` drawn from `lexical_token_ids`.
    #[must_use]
    pub fn default_tint_ids_by_role(&self) -> BTreeMap<ExoRoleEnvelope, Vec<u32>> {
        let pool: &[u32] = if !self.lexical_token_ids.is_empty() {
            &self.lexical_token_ids
        } else {
            &self.special_token_ids
        };
        let mut out = BTreeMap::new();
        if pool.is_empty() {
            return out;
        }
        for (idx, role) in ExoRoleEnvelope::ALL.into_iter().enumerate() {
            let t = pool[(pool.len().saturating_sub(1 + idx)) % pool.len()];
            out.insert(role, vec![t]);
        }
        out
    }
}
