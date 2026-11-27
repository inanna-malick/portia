use super::*;

/// Extract a compact `~60 MB` `inkling_skeleton.safetensors` shard from `checkpoint_dir`
/// via a `< 4 MiB` 2-pass header-first streaming writer (`256 KiB` chunks + atomic `fsync` & rename),
/// streaming only router, `RMSNorm`, `ShortConv`, `BlockAttnRes`/`MessageAttnRes`/`final_input`
/// query & norm tensors (+ `lm_head`/`embed_tokens` metadata) and skipping all `25 GB` MoE `experts` shards.
pub fn extract_inkling_skeleton(
    checkpoint_dir: &Path,
    output_safetensors_path: &Path,
) -> Result<SkeletonExtractionReceipt, InklingCompilerError> {
    let mut cfg = InklingCheckpointConfig::from_checkpoint_dir(checkpoint_dir).unwrap_or_default();
    let discovered = safetensors_surgeon::discover_checkpoint_shards(checkpoint_dir)
        .map_err(|e| skel_io_err(checkpoint_dir, e.to_string()))?;

    let mut headers_by_shard: BTreeMap<String, ParsedShardHeader> = BTreeMap::new();
    let mut owner_by_key: BTreeMap<String, (String, TensorInfo)> = BTreeMap::new();
    let mut skipped_cnt = 0usize;
    let mut expert_skipped_cnt = 0usize;
    let mut skipped_bytes = 0u64;

    let (layout_name, embed_key, lm_head_key) = if discovered.index_json.is_some() {
        let weight_map = &discovered.weight_map;
        if weight_map.is_empty() {
            return Err(skel_io_err(
                &checkpoint_dir.join("model.safetensors.index.json"),
                "empty weight_map in index",
            ));
        }
        let all_keys: BTreeSet<String> = weight_map.keys().cloned().collect();
        let (lname, e_k, u_k) = detect_vocab_layout_and_keys(&all_keys);
        let e_sc_k = format!("{e_k}_scale");
        let u_sc_k = format!("{u_k}_scale");

        let mut needed_shards = BTreeSet::new();
        for (raw_k, sname) in weight_map {
            let needed = canonicalize_skeleton_tensor_key(raw_k).is_some()
                || classify_cross_pass_query_key(raw_k).is_some()
                || raw_k == &e_k
                || raw_k == &u_k
                || raw_k == &e_sc_k
                || raw_k == &u_sc_k;
            if needed {
                needed_shards.insert(sname.clone());
            }
        }

        let mut all_shards = BTreeSet::new();
        for (raw_k, sname) in weight_map {
            all_shards.insert(sname.clone());
            if !needed_shards.contains(sname) {
                skipped_cnt += 1;
                if is_expert_tensor_key(raw_k) {
                    expert_skipped_cnt += 1;
                }
            }
        }
        for sname in &all_shards {
            if !needed_shards.contains(sname) {
                if let Ok(meta) = std::fs::metadata(checkpoint_dir.join(sname)) {
                    skipped_bytes += meta.len();
                }
            }
        }
        for sname in &needed_shards {
            let spath = checkpoint_dir.join(sname);
            let hdr = read_shard_header_only(&spath)?;
            for (k, info) in &hdr.tensors {
                owner_by_key.insert(k.clone(), (sname.clone(), info.clone()));
            }
            headers_by_shard.insert(sname.clone(), hdr);
        }
        (lname, e_k, u_k)
    } else {
        let sname = "model.safetensors";
        let spath = checkpoint_dir.join(sname);
        if !spath.is_file() {
            return Err(skel_io_err(
                checkpoint_dir,
                "neither model.safetensors.index.json nor model.safetensors found",
            ));
        }
        let hdr = read_shard_header_only(&spath)?;
        let mut all_keys = BTreeSet::new();
        for (k, info) in &hdr.tensors {
            all_keys.insert(k.clone());
            owner_by_key.insert(k.clone(), (sname.to_owned(), info.clone()));
        }
        headers_by_shard.insert(sname.to_owned(), hdr);
        detect_vocab_layout_and_keys(&all_keys)
    };

    #[allow(clippy::type_complexity)]
    let mut by_shard: BTreeMap<String, Vec<(String, String, TensorInfo)>> = BTreeMap::new();
    let mut cross_q_source: Option<(String, TensorInfo)> = None;
    let mut cross_kv_source: Option<(String, TensorInfo)> = None;

    for (raw_k, (sname, info)) in &owner_by_key {
        if let Some(canon_k) = canonicalize_skeleton_tensor_key(raw_k) {
            by_shard
                .entry(sname.clone())
                .or_default()
                .push((raw_k.clone(), canon_k, info.clone()));
        } else if let Some(half) = classify_cross_pass_query_key(raw_k) {
            match half {
                CrossPassQueryHalf::Queries => {
                    cross_q_source = Some((sname.clone(), info.clone()));
                }
                CrossPassQueryHalf::KvQueries => {
                    cross_kv_source = Some((sname.clone(), info.clone()));
                }
            }
        } else {
            skipped_cnt += 1;
            if is_expert_tensor_key(raw_k) {
                expert_skipped_cnt += 1;
            }
            skipped_bytes += (info.data_offsets.1 - info.data_offsets.0) as u64;
        }
    }

    let mut planned: BTreeMap<String, PlannedSkeletonTensor> = BTreeMap::new();
    for (sname, entries) in &by_shard {
        let spath = checkpoint_dir.join(sname);
        let data_start = headers_by_shard[sname].data_start;
        for (_, canon_k, info) in entries {
            if planned.contains_key(canon_k) {
                continue;
            }
            if info.data_offsets.1 < info.data_offsets.0 {
                return Err(skel_io_err(
                    &spath,
                    format!(
                        "invalid data_offsets {:?} on {canon_k}",
                        info.data_offsets
                    ),
                ));
            }
            let byte_len = info.data_offsets.1 - info.data_offsets.0;
            let abs_off = data_start + (info.data_offsets.0 as u64);
            if canon_k.ends_with(".mlp.gate.weight") && info.shape.len() == 2 {
                cfg.n_routed_experts = info.shape[0];
                cfg.hidden_size = info.shape[1];
            }
            let out_shape = if canon_k.ends_with(".conv1d.weight") && info.shape.len() == 2 {
                vec![info.shape[0], 1, info.shape[1]]
            } else {
                info.shape.clone()
            };
            validate_tensor_byte_len(info.dtype, &out_shape, byte_len, &spath, canon_k)?;
            planned.insert(
                canon_k.clone(),
                PlannedSkeletonTensor {
                    dtype: info.dtype,
                    shape: out_shape,
                    source: PlannedSkeletonTensorSource::ShardSlice {
                        shard_path: spath.clone(),
                        byte_offset: abs_off,
                        byte_len,
                    },
                },
            );
        }
    }

    if !planned.contains_key("model.message_input.query") {
        if let (Some((q_s, q_info)), Some((kv_s, kv_info))) = (&cross_q_source, &cross_kv_source) {
            let q_off = headers_by_shard[q_s].data_start + (q_info.data_offsets.0 as u64);
            let q_len = q_info.data_offsets.1 - q_info.data_offsets.0;
            let q_bytes = read_exact_span(&checkpoint_dir.join(q_s), q_off, q_len)?;

            let kv_off = headers_by_shard[kv_s].data_start + (kv_info.data_offsets.0 as u64);
            let kv_len = kv_info.data_offsets.1 - kv_info.data_offsets.0;
            let kv_bytes = read_exact_span(&checkpoint_dir.join(kv_s), kv_off, kv_len)?;

            let (m_dt, m_shape, m_bytes) =
                merge_tml_raw_message_queries(q_info, &q_bytes, kv_info, &kv_bytes, checkpoint_dir)?;
            planned.insert(
                "model.message_input.query".to_owned(),
                PlannedSkeletonTensor {
                    dtype: m_dt,
                    shape: m_shape,
                    source: PlannedSkeletonTensorSource::InMemory(m_bytes),
                },
            );
        }
    }

    let (embed_shape, embed_dtype) = owner_by_key
        .get(&embed_key)
        .map_or((Vec::new(), String::new()), |(_, info)| {
            (info.shape.clone(), dtype_label(info.dtype).to_owned())
        });
    let (mut lm_head_shape, lm_head_dtype) = owner_by_key
        .get(&lm_head_key)
        .map_or((Vec::new(), String::new()), |(_, info)| {
            (info.shape.clone(), dtype_label(info.dtype).to_owned())
        });
    if embed_shape.len() == 2 {
        cfg.hidden_size = embed_shape[1];
    }
    if lm_head_shape.len() == 2 && lm_head_shape[0] > cfg.unpadded_vocab_size {
        lm_head_shape[0] = cfg.unpadded_vocab_size;
    }

    // Extract compact special-token ISA slice (`<= 60` rows near `unpadded_vocab_size`, `< 600 KB`):
    if let Some((e_shard, e_info)) = owner_by_key.get(&embed_key) {
        if e_info.shape.len() == 2 {
            let v_rows = e_info.shape[0];
            let d = e_info.shape[1];
            let hi = if v_rows >= cfg.unpadded_vocab_size {
                cfg.unpadded_vocab_size.min(v_rows)
            } else {
                v_rows
            };
            let lo = if hi >= INKLING_UNPADDED_VOCAB_SIZE {
                199_998usize
            } else {
                hi.saturating_sub(60.min(hi))
            };
            if hi > lo {
                let ids_bytes: Vec<u8> = (lo..hi)
                    .flat_map(|tid| (tid as i32).to_le_bytes())
                    .collect();
                planned.insert(
                    "vocab.special_token_ids".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::I32,
                        shape: vec![hi - lo],
                        source: PlannedSkeletonTensorSource::InMemory(ids_bytes),
                    },
                );
                let elem_sz = e_info.dtype.bitsize() / 8;
                let row_bytes = d * elem_sz;
                let e_start = headers_by_shard[e_shard].data_start
                    + (e_info.data_offsets.0 as u64)
                    + ((lo * row_bytes) as u64);
                let e_raw = read_exact_span(
                    &checkpoint_dir.join(e_shard),
                    e_start,
                    (hi - lo) * row_bytes,
                )?;
                let e_scale_raw = if e_info.dtype == Dtype::F8_E4M3 && d.is_multiple_of(32) {
                    let esc_key = format!("{embed_key}_scale");
                    if let Some((esc_s, esc_i)) = owner_by_key.get(&esc_key) {
                        let sc_row_bytes = d / 32;
                        let sc_off = headers_by_shard[esc_s].data_start
                            + (esc_i.data_offsets.0 as u64)
                            + ((lo * sc_row_bytes) as u64);
                        Some(read_exact_span(
                            &checkpoint_dir.join(esc_s),
                            sc_off,
                            (hi - lo) * sc_row_bytes,
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let e_bf16 = convert_dense_rows_to_bf16_bytes(
                    &e_raw,
                    e_info.dtype,
                    e_scale_raw.as_deref(),
                    &checkpoint_dir.join(e_shard),
                    &embed_key,
                )?;
                planned.insert(
                    "vocab.special_embed_rows".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::BF16,
                        shape: vec![hi - lo, d],
                        source: PlannedSkeletonTensorSource::InMemory(e_bf16),
                    },
                );

                if let Some((u_shard, u_info)) = owner_by_key.get(&lm_head_key) {
                    if u_info.shape.len() == 2 && u_info.shape[0] >= hi && u_info.shape[1] == d {
                        let u_elem_sz = u_info.dtype.bitsize() / 8;
                        let u_row_bytes = d * u_elem_sz;
                        let u_start = headers_by_shard[u_shard].data_start
                            + (u_info.data_offsets.0 as u64)
                            + ((lo * u_row_bytes) as u64);
                        let u_raw = read_exact_span(
                            &checkpoint_dir.join(u_shard),
                            u_start,
                            (hi - lo) * u_row_bytes,
                        )?;
                        let u_scale_raw = if u_info.dtype == Dtype::F8_E4M3 && d.is_multiple_of(32) {
                            let usc_key = format!("{lm_head_key}_scale");
                            if let Some((usc_s, usc_i)) = owner_by_key.get(&usc_key) {
                                let sc_row_bytes = d / 32;
                                let sc_off = headers_by_shard[usc_s].data_start
                                    + (usc_i.data_offsets.0 as u64)
                                    + ((lo * sc_row_bytes) as u64);
                                Some(read_exact_span(
                                    &checkpoint_dir.join(usc_s),
                                    sc_off,
                                    (hi - lo) * sc_row_bytes,
                                )?)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let u_bf16 = convert_dense_rows_to_bf16_bytes(
                            &u_raw,
                            u_info.dtype,
                            u_scale_raw.as_deref(),
                            &checkpoint_dir.join(u_shard),
                            &lm_head_key,
                        )?;
                        planned.insert(
                            "vocab.special_lm_head_rows".to_owned(),
                            PlannedSkeletonTensor {
                                dtype: Dtype::BF16,
                                shape: vec![hi - lo, d],
                                source: PlannedSkeletonTensorSource::InMemory(u_bf16),
                            },
                        );
                    }
                }
            }

            // Extract canonical `< 128` lexical tint/starter slice (`vocab.lexical_*`):
            let lex_ids = select_canonical_lexical_token_ids(checkpoint_dir, v_rows, lo);
            if !lex_ids.is_empty() {
                let lex_ids_bytes: Vec<u8> = lex_ids
                    .iter()
                    .flat_map(|&tid| (tid as i32).to_le_bytes())
                    .collect();
                planned.insert(
                    "vocab.lexical_token_ids".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::I32,
                        shape: vec![lex_ids.len()],
                        source: PlannedSkeletonTensorSource::InMemory(lex_ids_bytes),
                    },
                );
                let lex_e_bf16 = read_sparse_rows_as_bf16_bytes(
                    checkpoint_dir,
                    &headers_by_shard,
                    &owner_by_key,
                    &embed_key,
                    e_shard,
                    e_info,
                    d,
                    &lex_ids,
                )?;
                planned.insert(
                    "vocab.lexical_embed_rows".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::BF16,
                        shape: vec![lex_ids.len(), d],
                        source: PlannedSkeletonTensorSource::InMemory(lex_e_bf16),
                    },
                );
                if let Some((u_shard, u_info)) = owner_by_key.get(&lm_head_key) {
                    let max_lex = lex_ids.iter().copied().max().unwrap_or(0) as usize;
                    if u_info.shape.len() == 2
                        && u_info.shape[0] > max_lex
                        && u_info.shape[1] == d
                    {
                        let lex_u_bf16 = read_sparse_rows_as_bf16_bytes(
                            checkpoint_dir,
                            &headers_by_shard,
                            &owner_by_key,
                            &lm_head_key,
                            u_shard,
                            u_info,
                            d,
                            &lex_ids,
                        )?;
                        planned.insert(
                            "vocab.lexical_lm_head_rows".to_owned(),
                            PlannedSkeletonTensor {
                                dtype: Dtype::BF16,
                                shape: vec![lex_ids.len(), d],
                                source: PlannedSkeletonTensorSource::InMemory(lex_u_bf16),
                            },
                        );
                    }
                }
            }
        }
    }

    if planned.is_empty() {
        return Err(skel_io_err(
            checkpoint_dir,
            "zero Inkling2Loop skeleton tensors discovered in checkpoint",
        ));
    }
    if !planned.contains_key("model.embed_tokens.embed_norm.weight") && cfg.hidden_size > 0 {
        let unit_bf16: Vec<u8> = std::iter::repeat_n(bf16::ONE.to_le_bytes(), cfg.hidden_size)
            .flatten()
            .collect();
        planned.insert(
            "model.embed_tokens.embed_norm.weight".to_owned(),
            PlannedSkeletonTensor {
                dtype: Dtype::BF16,
                shape: vec![cfg.hidden_size],
                source: PlannedSkeletonTensorSource::InMemory(unit_bf16),
            },
        );
    }

    let vocab_metadata = SkeletonVocabMetadata {
        source_key_layout: layout_name,
        embed_key,
        embed_shape,
        embed_dtype,
        lm_head_key,
        lm_head_shape,
        lm_head_dtype,
        unpadded_vocab_size: cfg.unpadded_vocab_size,
    };

    let cfg_json = serde_json::to_string(&cfg)
        .map_err(|e| skel_io_err(output_safetensors_path, format!("serializing config: {e}")))?;
    let vocab_json = serde_json::to_string(&vocab_metadata).map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("serializing vocab_metadata: {e}"),
        )
    })?;

    let mut meta_map = BTreeMap::new();
    meta_map.insert(
        "schema_version".to_owned(),
        PORTIA_INKLING_SKELETON_SCHEMA_V1.to_owned(),
    );
    meta_map.insert("config_json".to_owned(), cfg_json);
    meta_map.insert("vocab_metadata_json".to_owned(), vocab_json);

    stream_planned_skeleton_safetensors(&planned, &meta_map, output_safetensors_path)?;

    let skeleton_bytes = std::fs::metadata(output_safetensors_path)
        .map_err(|e| skel_io_err(output_safetensors_path, format!("stat output: {e}")))?
        .len();
    let num_router_layers = planned
        .keys()
        .filter(|k| k.ends_with(".mlp.gate.weight"))
        .count();
    let num_shortconv_kernels = planned
        .keys()
        .filter(|k| {
            k.ends_with(".post_attention_convolution.conv1d.weight")
                || k.ends_with(".post_mlp_convolution.conv1d.weight")
        })
        .count();

    Ok(SkeletonExtractionReceipt {
        output_path: output_safetensors_path.to_path_buf(),
        tensors_extracted: planned.len(),
        tensors_skipped: skipped_cnt,
        expert_tensors_skipped: expert_skipped_cnt,
        skeleton_bytes,
        skipped_bytes,
        hidden_size: cfg.hidden_size,
        num_layers: cfg.num_hidden_layers,
        num_router_layers,
        num_shortconv_kernels,
        vocab_metadata,
    })
}
