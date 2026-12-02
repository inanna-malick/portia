use super::*;

pub(crate) fn write_parquet_batch_atomic(
    batch: &RecordBatch,
    dest: &Path,
) -> Result<(), InklingCompilerError> {
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| bundle_io_err(dest, e.to_string()))?;
    }
    let tmp = sibling_tmp_path(dest);
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let write_res = (|| -> Result<(), InklingCompilerError> {
        let file = File::create(&tmp).map_err(|e| bundle_io_err(&tmp, e.to_string()))?;
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))
            .map_err(|e| bundle_io_err(&tmp, format!("ArrowWriter::try_new: {e}")))?;
        writer
            .write(batch)
            .map_err(|e| bundle_io_err(&tmp, format!("ArrowWriter::write: {e}")))?;
        let closed_file = writer
            .into_inner()
            .map_err(|e| bundle_io_err(&tmp, format!("ArrowWriter::into_inner: {e}")))?;
        closed_file
            .sync_all()
            .map_err(|e| bundle_io_err(&tmp, format!("sync_all: {e}")))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        bundle_io_err(dest, format!("rename tmp -> dest failed: {e}"))
    })
}

pub(crate) fn build_anchors_record_batch(
    anchors: &[D1AnchorRecord],
) -> Result<RecordBatch, InklingCompilerError> {
    let n = anchors.len();
    let mut turn_seqs_vec = Vec::with_capacity(n);
    let mut tok_idxs_vec = Vec::with_capacity(n);
    let mut kv_tokens_vec = Vec::with_capacity(n);
    let mut emitted_tids_vec = Vec::with_capacity(n);
    let mut route_domain_strs: Vec<Option<String>> = Vec::with_capacity(n);

    for (idx, row) in anchors.iter().enumerate() {
        if (row.anchor_id.get() as usize) != idx {
            return Err(InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch",
                reason: format!(
                    "anchors[{idx}].anchor_id={} must equal contiguous row index {idx}",
                    row.anchor_id
                ),
            });
        }
        if let Some(pid) = row.parent_anchor_id.as_anchor_id() {
            let pid_u = pid.get() as usize;
            if pid_u >= n || pid_u == idx {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "build_anchors_record_batch::parent_anchor_id",
                    reason: format!(
                        "anchor_id={idx} has invalid parent_anchor_id={pid} (n_anchors={n})"
                    ),
                });
            }
        }
        turn_seqs_vec.push(i32::try_from(row.turn_seq).map_err(|_| {
            InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch::turn_seq",
                reason: format!("turn_seq {} overflows Int32", row.turn_seq),
            }
        })?);
        tok_idxs_vec.push(i32::try_from(row.tok_idx.get()).map_err(|_| {
            InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch::tok_idx",
                reason: format!("tok_idx {} overflows Int32", row.tok_idx),
            }
        })?);
        kv_tokens_vec.push(i32::try_from(row.kv_tokens).map_err(|_| {
            InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch::kv_tokens",
                reason: format!("kv_tokens {} overflows Int32", row.kv_tokens),
            }
        })?);
        emitted_tids_vec.push(match row.emitted_token_id {
            Some(tid) => {
                Some(
                    i32::try_from(tid.get()).map_err(|_| InklingCompilerError::InvalidSpec {
                        context: "build_anchors_record_batch::emitted_token_id",
                        reason: format!("emitted_token_id {} overflows Int32", tid),
                    })?,
                )
            }
            None => None,
        });
        for (ctx, val) in [
            (
                "build_anchors_record_batch::orient_entropy_nats",
                row.orient_entropy_nats,
            ),
            (
                "build_anchors_record_batch::opcode_margin_logits",
                row.opcode_margin_logits,
            ),
            (
                "build_anchors_record_batch::v41_whitened_max_lag4_cos",
                row.v41_whitened_max_lag4_cos,
            ),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite { context: ctx });
                }
            }
        }
        route_domain_strs.push(
            row.route_score_domain
                .as_ref()
                .map(RouteScoreDomain::to_wire_string),
        );
    }

    let schema = d1_anchors_arrow_schema();
    validate_zero_float_vector_columns(
        &schema,
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
        false,
    )?;

    let anchor_ids: Int64Array = anchors.iter().map(|r| r.anchor_id.as_i64()).collect();
    let parent_ids: Int64Array = anchors
        .iter()
        .map(|r| r.parent_anchor_id.to_optional_i64())
        .collect();
    let run_ids: StringArray = anchors.iter().map(|r| Some(r.run_id.as_str())).collect();
    let task_ids: StringArray = anchors.iter().map(|r| Some(r.task_id.as_str())).collect();
    let arms: StringArray = anchors.iter().map(|r| Some(r.arm.as_str())).collect();
    let habitats: StringArray = anchors.iter().map(|r| Some(r.habitat.as_str())).collect();
    let actor_ids: StringArray = anchors.iter().map(|r| Some(r.actor_id.as_str())).collect();
    let role_stances: StringArray = anchors
        .iter()
        .map(|r| Some(r.role_stance.as_str()))
        .collect();
    let turn_seqs: Int32Array = Int32Array::from(turn_seqs_vec);
    let anchor_kinds: StringArray = anchors
        .iter()
        .map(|r| Some(r.anchor_kind.as_str()))
        .collect();
    let tok_idxs: Int32Array = Int32Array::from(tok_idxs_vec);
    let channels: StringArray = anchors.iter().map(|r| Some(r.channel.as_str())).collect();
    let exit_codes: Int32Array = anchors.iter().map(D1AnchorRecord::exit_code).collect();
    let mutated: BooleanArray = anchors.iter().map(D1AnchorRecord::mutated).collect();
    let bounced: BooleanArray = anchors.iter().map(|r| Some(r.bounced)).collect();
    let kv_tokens: Int32Array = Int32Array::from(kv_tokens_vec);
    let orient_ent: Float32Array = anchors.iter().map(|r| r.orient_entropy_nats).collect();
    let opcode_margin: Float32Array = anchors.iter().map(|r| r.opcode_margin_logits).collect();
    let v41_cos: Float32Array = anchors
        .iter()
        .map(|r| r.v41_whitened_max_lag4_cos)
        .collect();
    let h0_pass: BooleanArray = anchors
        .iter()
        .map(D1AnchorRecord::effective_h0_pass)
        .collect();
    let payload_prev: StringArray = anchors
        .iter()
        .map(|r| Some(r.payload_preview.as_str()))
        .collect();
    let obs_prev: StringArray = anchors
        .iter()
        .map(|r| Some(r.obs_preview.as_str()))
        .collect();
    let actor_paths: StringArray = anchors.iter().map(|r| r.actor_path.as_deref()).collect();
    let route_domains: StringArray = route_domain_strs.iter().map(|s| s.as_deref()).collect();
    let emitted_tids: Int32Array = emitted_tids_vec.into_iter().collect();
    let phenom_tags: StringArray = anchors
        .iter()
        .map(|r| r.phenomenon_tag.as_deref())
        .collect();
    let repo_slugs: StringArray = anchors
        .iter()
        .map(|r| r.repo_slug.as_ref().map(RepoSlug::as_str))
        .collect();
    let role_wires: Vec<String> = anchors
        .iter()
        .map(|r| r.trajectory_role.to_wire_string())
        .collect();
    let provenance = anchors.iter().map(|r| {
        r.capture_provenance.as_ref().map(serde_json::to_string).transpose()
    }).collect::<Result<Vec<_>, _>>().map_err(|e| InklingCompilerError::InvalidSpec {
        context: "D1 capture provenance", reason: e.to_string(),
    })?;
    let trajectory_roles: StringArray = role_wires.iter().map(|s| Some(s.as_str())).collect();

    let columns: Vec<ArrayRef> = vec![
        Arc::new(anchor_ids),
        Arc::new(parent_ids),
        Arc::new(run_ids),
        Arc::new(task_ids),
        Arc::new(arms),
        Arc::new(habitats),
        Arc::new(actor_ids),
        Arc::new(role_stances),
        Arc::new(turn_seqs),
        Arc::new(anchor_kinds),
        Arc::new(tok_idxs),
        Arc::new(channels),
        Arc::new(exit_codes),
        Arc::new(mutated),
        Arc::new(bounced),
        Arc::new(kv_tokens),
        Arc::new(orient_ent),
        Arc::new(opcode_margin),
        Arc::new(v41_cos),
        Arc::new(h0_pass),
        Arc::new(payload_prev),
        Arc::new(obs_prev),
        Arc::new(actor_paths),
        Arc::new(route_domains),
        Arc::new(emitted_tids),
        Arc::new(phenom_tags),
        Arc::new(repo_slugs),
        Arc::new(trajectory_roles),
        Arc::new(StringArray::from(provenance)),
    ];

    RecordBatch::try_new(schema, columns).map_err(|e| InklingCompilerError::InvalidSpec {
        context: "build_anchors_record_batch",
        reason: e.to_string(),
    })
}

pub(crate) fn build_expert_fires_record_batch(
    fires: &[D1ExpertFireRecord],
    n_anchors: usize,
) -> Result<RecordBatch, InklingCompilerError> {
    let schema = d1_expert_fires_arrow_schema();
    validate_zero_float_vector_columns(
        &schema,
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
        true,
    )?;

    let mut aids = Vec::with_capacity(fires.len());
    let mut visits = Vec::with_capacity(fires.len());
    let mut layers = Vec::with_capacity(fires.len());
    let mut flat_ids = Vec::with_capacity(fires.len() * D1_TOP_K_EXPERTS_FIXED_WIDTH);
    let mut flat_weights = Vec::with_capacity(fires.len() * D1_TOP_K_EXPERTS_FIXED_WIDTH);

    for ef in fires {
        if (ef.anchor_id.get() as usize) >= n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "build_expert_fires_record_batch",
                reason: format!(
                    "expert_fires anchor_id={} out of 0..{n_anchors}",
                    ef.anchor_id
                ),
            });
        }
        validate_inkling_visit_and_layer(
            ef.visit_idx,
            Some(ef.layer),
            "build_expert_fires_record_batch",
        )?;
        let v_u8 =
            u8::try_from(ef.visit_idx.get()).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "build_expert_fires_record_batch::visit_idx",
                reason: format!("visit_idx={} exceeds u8", ef.visit_idx),
            })?;
        let l_u8 = u8::try_from(ef.layer.get()).map_err(|_| InklingCompilerError::InvalidSpec {
            context: "build_expert_fires_record_batch::layer",
            reason: format!("layer={} exceeds u8", ef.layer),
        })?;
        let (ids8, w8) = pad_or_trim_top8(&ef.top8_ids, &ef.top8_weights)?;
        aids.push(ef.anchor_id.as_i64());
        visits.push(v_u8);
        layers.push(l_u8);
        flat_ids.extend_from_slice(&ids8);
        flat_weights.extend_from_slice(&w8);
    }

    let width = D1_TOP_K_EXPERTS_FIXED_WIDTH as i32;
    let ids_list = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::UInt8, false)),
        width,
        Arc::new(UInt8Array::from(flat_ids)),
        None,
    )
    .map_err(|e| InklingCompilerError::InvalidSpec {
        context: "build_expert_fires_record_batch::top8_ids",
        reason: e.to_string(),
    })?;
    let weights_list = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        width,
        Arc::new(Float32Array::from(flat_weights)),
        None,
    )
    .map_err(|e| InklingCompilerError::InvalidSpec {
        context: "build_expert_fires_record_batch::top8_weights",
        reason: e.to_string(),
    })?;

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(aids)),
            Arc::new(UInt8Array::from(visits)),
            Arc::new(UInt8Array::from(layers)),
            Arc::new(ids_list),
            Arc::new(weights_list),
        ],
    )
    .map_err(|e| InklingCompilerError::InvalidSpec {
        context: "build_expert_fires_record_batch",
        reason: e.to_string(),
    })
}

pub(crate) fn build_attn_spans_record_batch(
    spans: &[D1AttnSpanRecord],
    n_anchors: usize,
) -> Result<RecordBatch, InklingCompilerError> {
    let schema = d1_attn_spans_arrow_schema();
    validate_zero_float_vector_columns(
        &schema,
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
        false,
    )?;

    let mut visits_vec = Vec::with_capacity(spans.len());
    for sp in spans {
        if (sp.anchor_id.get() as usize) >= n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "build_attn_spans_record_batch",
                reason: format!(
                    "attn_spans anchor_id={} out of 0..{n_anchors}",
                    sp.anchor_id
                ),
            });
        }
        validate_inkling_visit_and_layer(sp.visit_idx, None, "build_attn_spans_record_batch")?;
        let v_u8 =
            u8::try_from(sp.visit_idx.get()).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "build_attn_spans_record_batch::visit_idx",
                reason: format!("visit_idx={} exceeds u8", sp.visit_idx),
            })?;
        if !sp.attn_mass.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "build_attn_spans_record_batch::attn_mass",
            });
        }
        visits_vec.push(v_u8);
    }

    let aids: Int64Array = spans.iter().map(|s| s.anchor_id.as_i64()).collect();
    let visits: UInt8Array = UInt8Array::from(visits_vec);
    let heads: UInt8Array = spans.iter().map(|s| s.head_id).collect();
    let kinds: StringArray = spans.iter().map(|s| Some(s.span_kind.as_str())).collect();
    let masses: Float32Array = spans.iter().map(|s| s.attn_mass).collect();

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(aids),
            Arc::new(visits),
            Arc::new(heads),
            Arc::new(kinds),
            Arc::new(masses),
        ],
    )
    .map_err(|e| InklingCompilerError::InvalidSpec {
        context: "build_attn_spans_record_batch",
        reason: e.to_string(),
    })
}
