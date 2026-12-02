use super::*;

/// Read and validate `anchors.parquet` in pure Rust (`0` Python subprocesses), tolerating
/// 22-column base tables, 26-column Phenomenon Vault tables, and 28-column tables.
pub fn read_d1_anchors_parquet(path: &Path) -> Result<Vec<D1AnchorRecord>, InklingCompilerError> {
    let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
    read_d1_anchors_parquet_from_file(file, path)
}

pub(crate) fn read_d1_anchors_parquet_from_file(
    file: File,
    path: &Path,
) -> Result<Vec<D1AnchorRecord>, InklingCompilerError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| bundle_io_err(path, format!("invalid Parquet footer: {e}")))?;
    validate_zero_float_vector_columns(
        builder.schema(),
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
        false,
    )?;

    let required_22 = [
        "anchor_id",
        "parent_anchor_id",
        "run_id",
        "task_id",
        "arm",
        "habitat",
        "actor_id",
        "role_stance",
        "turn_seq",
        "anchor_kind",
        "tok_idx",
        "channel",
        "exit_code",
        "mutated",
        "bounced",
        "kv_tokens",
        "orient_entropy_nats",
        "opcode_margin_logits",
        "v41_whitened_max_lag4_cos",
        "h0_pass",
        "payload_preview",
        "obs_preview",
    ];
    for req_col in required_22 {
        if builder.schema().column_with_name(req_col).is_none() {
            return Err(bundle_io_err(
                path,
                format!("anchors.parquet missing required column {req_col:?}"),
            ));
        }
    }

    let reader = builder
        .build()
        .map_err(|e| bundle_io_err(path, format!("building Parquet reader: {e}")))?;

    let mut out = Vec::new();
    for batch_res in reader {
        let batch =
            batch_res.map_err(|e| bundle_io_err(path, format!("reading RecordBatch: {e}")))?;
        let req_col = |name: &str| -> Result<&ArrayRef, InklingCompilerError> {
            batch
                .column_by_name(name)
                .ok_or_else(|| bundle_io_err(path, format!("missing column {name:?}")))
        };
        let c_aid = req_col("anchor_id")?;
        let c_pid = req_col("parent_anchor_id")?;
        let c_run = req_col("run_id")?;
        let c_task = req_col("task_id")?;
        let c_arm = req_col("arm")?;
        let c_hab = req_col("habitat")?;
        let c_actor = req_col("actor_id")?;
        let c_role = req_col("role_stance")?;
        let c_turn = req_col("turn_seq")?;
        let c_kind = req_col("anchor_kind")?;
        let c_tok = req_col("tok_idx")?;
        let c_chan = req_col("channel")?;
        let c_exit = req_col("exit_code")?;
        let c_mut = req_col("mutated")?;
        let c_bounced = req_col("bounced")?;
        let c_kv = req_col("kv_tokens")?;
        let c_ent = req_col("orient_entropy_nats")?;
        let c_mar = req_col("opcode_margin_logits")?;
        let c_v41 = req_col("v41_whitened_max_lag4_cos")?;
        let c_h0 = req_col("h0_pass")?;
        let c_pay = req_col("payload_preview")?;
        let c_obs = req_col("obs_preview")?;

        let c_apath = batch.column_by_name("actor_path");
        let c_rdom = batch.column_by_name("route_score_domain");
        let c_etok = batch.column_by_name("emitted_token_id");
        let c_ptag = batch.column_by_name("phenomenon_tag");
        let c_rslug = batch.column_by_name("repo_slug");
        let c_trole = batch.column_by_name("trajectory_role");

        for r in 0..batch.num_rows() {
            let expected_aid = out.len();
            let aid_i64 = read_i64_at(c_aid.as_ref(), r, "anchor_id", path)?
                .ok_or_else(|| bundle_io_err(path, "null anchor_id"))?;
            if aid_i64 != (expected_aid as i64) {
                return Err(bundle_io_err(
                    path,
                    format!(
                        "anchors.parquet anchor_id at row {expected_aid} must equal {expected_aid}, got {aid_i64}"
                    ),
                ));
            }
            let parent_anchor_id = match read_i64_at(c_pid.as_ref(), r, "parent_anchor_id", path)? {
                None => AnchorParent::Root,
                Some(p) => {
                    let pu = usize::try_from(p).map_err(|_| {
                        bundle_io_err(path, format!("negative parent_anchor_id={p}"))
                    })?;
                    if pu == expected_aid {
                        return Err(bundle_io_err(
                            path,
                            format!("self-referential parent_anchor_id={pu}"),
                        ));
                    }
                    AnchorParent::ChildOf(AnchorId::new(pu as u64))
                }
            };
            let raw_arm = read_str_at(c_arm.as_ref(), r, "arm", path)?
                .ok_or_else(|| bundle_io_err(path, "null arm"))?;
            let arm = normalize_d1_arm_name(&raw_arm)?;
            let raw_kind = read_str_at(c_kind.as_ref(), r, "anchor_kind", path)?
                .ok_or_else(|| bundle_io_err(path, "null anchor_kind"))?;
            let anchor_kind = normalize_d1_anchor_kind(&raw_kind)?;
            let raw_role = read_str_at(c_role.as_ref(), r, "role_stance", path)?
                .ok_or_else(|| bundle_io_err(path, "null role_stance"))?;
            let role_stance = if raw_role.trim().is_empty() {
                ExoRoleStance::Implementer
            } else {
                ExoRoleStance::from_label(&raw_role).ok_or_else(|| {
                    bundle_io_err(path, format!("invalid role_stance {raw_role:?}"))
                })?
            };
            let raw_turn = read_i32_at(c_turn.as_ref(), r, "turn_seq", path)?
                .ok_or_else(|| bundle_io_err(path, "null turn_seq"))?;
            let turn_seq = u32::try_from(raw_turn)
                .map_err(|_| bundle_io_err(path, format!("negative turn_seq={raw_turn}")))?;
            let raw_tok = read_i32_at(c_tok.as_ref(), r, "tok_idx", path)?
                .ok_or_else(|| bundle_io_err(path, "null tok_idx"))?;
            let tok_idx = TokenOffset::try_from(i64::from(raw_tok))
                .map_err(|_| bundle_io_err(path, format!("negative tok_idx={raw_tok}")))?;
            let raw_kv = read_i32_at(c_kv.as_ref(), r, "kv_tokens", path)?
                .ok_or_else(|| bundle_io_err(path, "null kv_tokens"))?;
            let kv_tokens = u32::try_from(raw_kv)
                .map_err(|_| bundle_io_err(path, format!("negative kv_tokens={raw_kv}")))?;
            let exit_code = read_i32_at(c_exit.as_ref(), r, "exit_code", path)?;
            let mutated = read_bool_at(c_mut.as_ref(), r, "mutated", path)?;
            let h0_pass = read_bool_at(c_h0.as_ref(), r, "h0_pass", path)?;
            let route_score_domain = match c_rdom {
                Some(c) => match read_str_at(c.as_ref(), r, "route_score_domain", path)?
                    .filter(|s| !s.trim().is_empty())
                {
                    Some(raw_dom) => Some(raw_dom.parse::<RouteScoreDomain>().map_err(|e| {
                        bundle_io_err(path, format!("invalid route_score_domain {raw_dom:?}: {e}"))
                    })?),
                    None => None,
                },
                None => None,
            };
            let emitted_token_id = match c_etok {
                Some(c) => match read_i32_at(c.as_ref(), r, "emitted_token_id", path)? {
                    Some(v) => {
                        let u = u32::try_from(v).map_err(|_| {
                            bundle_io_err(path, format!("negative emitted_token_id={v}"))
                        })?;
                        Some(TokenId::new(u))
                    }
                    None => None,
                },
                None => None,
            };

            let capture_provenance = if let Some(column) = batch.column_by_name("capture_provenance") {
                read_str_at(column.as_ref(), r, "capture_provenance", path)?
                    .map(|text| serde_json::from_str(&text))
                    .transpose().map_err(|e| bundle_io_err(path, format!("invalid capture_provenance: {e}")))?
            } else { None };
            out.push(D1AnchorRecord {
                capture_provenance,
                anchor_id: AnchorId::new(expected_aid as u64),
                parent_anchor_id,
                run_id: read_str_at(c_run.as_ref(), r, "run_id", path)?
                    .ok_or_else(|| bundle_io_err(path, "null run_id"))?,
                task_id: read_str_at(c_task.as_ref(), r, "task_id", path)?
                    .ok_or_else(|| bundle_io_err(path, "null task_id"))?,
                arm,
                habitat: read_str_at(c_hab.as_ref(), r, "habitat", path)?
                    .ok_or_else(|| bundle_io_err(path, "null habitat"))?,
                actor_id: read_str_at(c_actor.as_ref(), r, "actor_id", path)?
                    .ok_or_else(|| bundle_io_err(path, "null actor_id"))?,
                role_stance,
                turn_seq,
                anchor_kind,
                tok_idx,
                channel: read_str_at(c_chan.as_ref(), r, "channel", path)?
                    .ok_or_else(|| bundle_io_err(path, "null channel"))?,
                process_exit: ProcessExitState::from_optional_i32(exit_code),
                tree_mutation: WorkspaceMutationState::from_optional_bool(mutated),
                episode_verdict: EpisodeH0Verdict::from_optional_bool(h0_pass),
                bounced: read_bool_at(c_bounced.as_ref(), r, "bounced", path)?
                    .ok_or_else(|| bundle_io_err(path, "null bounced"))?,
                kv_tokens,
                orient_entropy_nats: read_f32_at(c_ent.as_ref(), r, "orient_entropy_nats", path)?,
                opcode_margin_logits: read_f32_at(c_mar.as_ref(), r, "opcode_margin_logits", path)?,
                v41_whitened_max_lag4_cos: read_f32_at(
                    c_v41.as_ref(),
                    r,
                    "v41_whitened_max_lag4_cos",
                    path,
                )?,
                payload_preview: read_str_at(c_pay.as_ref(), r, "payload_preview", path)?
                    .ok_or_else(|| bundle_io_err(path, "null payload_preview"))?,
                obs_preview: read_str_at(c_obs.as_ref(), r, "obs_preview", path)?
                    .ok_or_else(|| bundle_io_err(path, "null obs_preview"))?,
                actor_path: match c_apath {
                    Some(c) => {
                        read_str_at(c.as_ref(), r, "actor_path", path)?.filter(|s| !s.is_empty())
                    }
                    None => None,
                },
                route_score_domain,
                emitted_token_id,
                phenomenon_tag: match c_ptag {
                    Some(c) => read_str_at(c.as_ref(), r, "phenomenon_tag", path)?
                        .filter(|s| !s.is_empty()),
                    None => None,
                },
                repo_slug: match c_rslug {
                    Some(c) => match read_str_at(c.as_ref(), r, "repo_slug", path)?
                        .filter(|s| !s.trim().is_empty())
                    {
                        Some(raw_slug) => Some(RepoSlug::try_new(&raw_slug).map_err(|e| {
                            bundle_io_err(path, format!("invalid repo_slug {raw_slug:?}: {e}"))
                        })?),
                        None => None,
                    },
                    None => None,
                },
                trajectory_role: match c_trole {
                    Some(c) => match read_str_at(c.as_ref(), r, "trajectory_role", path)?
                        .filter(|s| !s.trim().is_empty())
                    {
                        Some(raw_role) => raw_role.parse::<TrajectoryRole>().map_err(|e| {
                            bundle_io_err(
                                path,
                                format!("invalid trajectory_role {raw_role:?}: {e}"),
                            )
                        })?,
                        None => TrajectoryRole::PrimaryEpisode,
                    },
                    None => TrajectoryRole::PrimaryEpisode,
                },
            });
        }
    }

    let n_total = out.len();
    for rec in &out {
        if let Some(pid) = rec.parent_anchor_id.as_anchor_id() {
            if (pid.get() as usize) >= n_total {
                return Err(bundle_io_err(
                    path,
                    format!(
                        "anchor_id={} has out-of-bounds parent_anchor_id={pid} (n_anchors={n_total})",
                        rec.anchor_id
                    ),
                ));
            }
        }
    }
    Ok(out)
}

/// Read and validate `expert_fires.parquet` in pure Rust.
pub fn read_d1_expert_fires_parquet(
    path: &Path,
) -> Result<Vec<D1ExpertFireRecord>, InklingCompilerError> {
    let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
    read_d1_expert_fires_parquet_from_file(file, path)
}

pub(crate) fn read_d1_expert_fires_parquet_from_file(
    file: File,
    path: &Path,
) -> Result<Vec<D1ExpertFireRecord>, InklingCompilerError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| bundle_io_err(path, format!("invalid Parquet footer: {e}")))?;
    validate_zero_float_vector_columns(
        builder.schema(),
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
        true,
    )?;
    let reader = builder
        .build()
        .map_err(|e| bundle_io_err(path, format!("building Parquet reader: {e}")))?;

    let mut out = Vec::new();
    for batch_res in reader {
        let batch =
            batch_res.map_err(|e| bundle_io_err(path, format!("reading RecordBatch: {e}")))?;
        let c_aid = batch
            .column_by_name("anchor_id")
            .ok_or_else(|| bundle_io_err(path, "missing anchor_id"))?;
        let c_vis = batch
            .column_by_name("visit_idx")
            .and_then(|c| c.as_any().downcast_ref::<UInt8Array>())
            .ok_or_else(|| bundle_io_err(path, "missing UInt8 visit_idx"))?;
        let c_lyr = batch
            .column_by_name("layer")
            .and_then(|c| c.as_any().downcast_ref::<UInt8Array>())
            .ok_or_else(|| bundle_io_err(path, "missing UInt8 layer"))?;
        let c_ids = batch
            .column_by_name("top8_ids")
            .and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>())
            .ok_or_else(|| bundle_io_err(path, "missing FixedSizeList top8_ids"))?;
        let c_w = batch
            .column_by_name("top8_weights")
            .and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>())
            .ok_or_else(|| bundle_io_err(path, "missing FixedSizeList top8_weights"))?;

        let expected_w = D1_TOP_K_EXPERTS_FIXED_WIDTH as i32;
        if c_ids.value_length() != expected_w || c_w.value_length() != expected_w {
            return Err(bundle_io_err(
                path,
                format!(
                    "expert_fires FixedSizeList width mismatch: top8_ids={}, top8_weights={} (expected {expected_w})",
                    c_ids.value_length(),
                    c_w.value_length()
                ),
            ));
        }

        for r in 0..batch.num_rows() {
            if c_vis.is_null(r) || c_lyr.is_null(r) || c_ids.is_null(r) || c_w.is_null(r) {
                return Err(bundle_io_err(
                    path,
                    format!("null value in non-nullable expert_fires column at row {r}"),
                ));
            }
            let aid_i64 = read_i64_at(c_aid.as_ref(), r, "anchor_id", path)?
                .ok_or_else(|| bundle_io_err(path, "null anchor_id"))?;
            let anchor_id = AnchorId::try_from(aid_i64)
                .map_err(|_| bundle_io_err(path, format!("negative anchor_id={aid_i64}")))?;
            let visit_idx = VisitStepIndex::new(usize::from(c_vis.value(r)));
            let layer = LayerIndex::new(usize::from(c_lyr.value(r)));
            validate_inkling_visit_and_layer(
                visit_idx,
                Some(layer),
                "read_d1_expert_fires_parquet",
            )?;

            let id_slice = c_ids.value(r);
            let id_u8 = id_slice
                .as_any()
                .downcast_ref::<UInt8Array>()
                .ok_or_else(|| bundle_io_err(path, "top8_ids element must be UInt8"))?;
            let w_slice = c_w.value(r);
            let w_f32 = w_slice
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| bundle_io_err(path, "top8_weights element must be Float32"))?;
            if id_u8.null_count() > 0 || w_f32.null_count() > 0 {
                return Err(bundle_io_err(
                    path,
                    format!("null item inside FixedSizeList at expert_fires row {r}"),
                ));
            }

            let (top8_ids, top8_weights) = parse_and_strip_top8_pairs(
                id_u8.values(),
                w_f32.values(),
                "read_d1_expert_fires_parquet",
            )?;

            out.push(D1ExpertFireRecord {
                anchor_id,
                visit_idx,
                layer,
                top8_ids,
                top8_weights,
            });
        }
    }
    Ok(out)
}

/// Read and validate `attn_spans.parquet` in pure Rust.
pub fn read_d1_attn_spans_parquet(
    path: &Path,
) -> Result<Vec<D1AttnSpanRecord>, InklingCompilerError> {
    let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
    read_d1_attn_spans_parquet_from_file(file, path)
}

pub(crate) fn read_d1_attn_spans_parquet_from_file(
    file: File,
    path: &Path,
) -> Result<Vec<D1AttnSpanRecord>, InklingCompilerError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| bundle_io_err(path, format!("invalid Parquet footer: {e}")))?;
    validate_zero_float_vector_columns(
        builder.schema(),
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
        false,
    )?;
    let reader = builder
        .build()
        .map_err(|e| bundle_io_err(path, format!("building Parquet reader: {e}")))?;

    let mut out = Vec::new();
    for batch_res in reader {
        let batch =
            batch_res.map_err(|e| bundle_io_err(path, format!("reading RecordBatch: {e}")))?;
        let c_aid = batch
            .column_by_name("anchor_id")
            .ok_or_else(|| bundle_io_err(path, "missing anchor_id"))?;
        let c_vis = batch
            .column_by_name("visit_idx")
            .and_then(|c| c.as_any().downcast_ref::<UInt8Array>())
            .ok_or_else(|| bundle_io_err(path, "missing UInt8 visit_idx"))?;
        let c_head = batch
            .column_by_name("head_id")
            .and_then(|c| c.as_any().downcast_ref::<UInt8Array>())
            .ok_or_else(|| bundle_io_err(path, "missing UInt8 head_id"))?;
        let c_kind = batch
            .column_by_name("span_kind")
            .ok_or_else(|| bundle_io_err(path, "missing span_kind"))?;
        let c_mass = batch
            .column_by_name("attn_mass")
            .ok_or_else(|| bundle_io_err(path, "missing attn_mass"))?;

        for r in 0..batch.num_rows() {
            if c_vis.is_null(r) || c_head.is_null(r) {
                return Err(bundle_io_err(
                    path,
                    format!("null value in non-nullable attn_spans column at row {r}"),
                ));
            }
            let aid_i64 = read_i64_at(c_aid.as_ref(), r, "anchor_id", path)?
                .ok_or_else(|| bundle_io_err(path, "null anchor_id"))?;
            let anchor_id = AnchorId::try_from(aid_i64)
                .map_err(|_| bundle_io_err(path, format!("negative anchor_id={aid_i64}")))?;
            let visit_idx = VisitStepIndex::new(usize::from(c_vis.value(r)));
            validate_inkling_visit_and_layer(visit_idx, None, "read_d1_attn_spans_parquet")?;
            let span_kind = read_str_at(c_kind.as_ref(), r, "span_kind", path)?
                .ok_or_else(|| bundle_io_err(path, "null span_kind"))?;
            let attn_mass = read_f32_at(c_mass.as_ref(), r, "attn_mass", path)?
                .ok_or_else(|| bundle_io_err(path, "null attn_mass"))?;
            out.push(D1AttnSpanRecord {
                anchor_id,
                visit_idx,
                head_id: c_head.value(r),
                span_kind,
                attn_mass,
            });
        }
    }
    Ok(out)
}
