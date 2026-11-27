//! Pure-Rust Apache Arrow/Parquet (`zstd`) schemas, record-batch encoders, atomic writer, and
//! open-FD Parquet readers for `anchors.parquet`, `expert_fires.parquet`, and `attn_spans.parquet`.

use super::{
    bundle_io_err, normalize_d1_anchor_kind, normalize_d1_arm_name, parse_and_strip_top8_pairs,
    sibling_tmp_path, validate_inkling_visit_and_layer, D1AttnSpanRecord, D1ExpertFireRecord,
    D1_TOP_K_EXPERTS_FIXED_WIDTH,
};
use crate::inkling::{D1AnchorRecord, InklingCompilerError};
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, StringViewArray, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    EpisodeH0Verdict, ParquetSafetensorsBundlePaths, ProcessExitState, RepoSlug, RouteScoreDomain,
    TrajectoryRole, WorkspaceMutationState,
};
use portia_core::{
    AnchorId, AnchorParent, ExoRoleStance, ExpertIndex, LayerIndex, TokenId, TokenOffset,
};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Right-pad `(expert_ids, expert_weights)` (`<= 8` base experts `< 128`) to exact fixed width `8` (`255` / `0.0`).
pub fn pad_or_trim_top8(
    expert_ids: &[ExpertIndex],
    expert_weights: &[f32],
) -> Result<([u8; D1_TOP_K_EXPERTS_FIXED_WIDTH], [f32; D1_TOP_K_EXPERTS_FIXED_WIDTH]), InklingCompilerError>
{
    if expert_ids.len() != expert_weights.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "pad_or_trim_top8",
            expected: expert_ids.len(),
            actual: expert_weights.len(),
        });
    }
    if expert_ids.len() > D1_TOP_K_EXPERTS_FIXED_WIDTH {
        return Err(InklingCompilerError::InvalidSpec {
            context: "pad_or_trim_top8",
            reason: format!(
                "expert_ids length {} exceeds fixed width {D1_TOP_K_EXPERTS_FIXED_WIDTH}",
                expert_ids.len()
            ),
        });
    }
    let mut ids = [ExpertIndex::PARQUET_PAD_SENTINEL; D1_TOP_K_EXPERTS_FIXED_WIDTH];
    let mut weights = [0.0_f32; D1_TOP_K_EXPERTS_FIXED_WIDTH];
    for idx in 0..expert_ids.len() {
        let eid = expert_ids[idx];
        if !eid.is_base_inkling_expert() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "pad_or_trim_top8::expert_ids",
                reason: format!(
                    "expert index {} out of Inkling base range 0..{}",
                    eid.get(),
                    ExpertIndex::INKLING_BASE_EXPERT_COUNT
                ),
            });
        }
        let w = expert_weights[idx];
        if !w.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "pad_or_trim_top8::expert_weights",
            });
        }
        ids[idx] = eid.get();
        weights[idx] = w;
    }
    Ok((ids, weights))
}

/// Canonical 28-column Arrow schema matching `ANCHORS_ARROW_SCHEMA` in `scripts/inkling_lab/bundle_io.py`.
#[must_use]
pub fn d1_anchors_arrow_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("anchor_id", DataType::Int64, false),
        Field::new("parent_anchor_id", DataType::Int64, true),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("task_id", DataType::Utf8, false),
        Field::new("arm", DataType::Utf8, false),
        Field::new("habitat", DataType::Utf8, false),
        Field::new("actor_id", DataType::Utf8, false),
        Field::new("role_stance", DataType::Utf8, false),
        Field::new("turn_seq", DataType::Int32, false),
        Field::new("anchor_kind", DataType::Utf8, false),
        Field::new("tok_idx", DataType::Int32, false),
        Field::new("channel", DataType::Utf8, false),
        Field::new("exit_code", DataType::Int32, true),
        Field::new("mutated", DataType::Boolean, true),
        Field::new("bounced", DataType::Boolean, false),
        Field::new("kv_tokens", DataType::Int32, false),
        Field::new("orient_entropy_nats", DataType::Float32, true),
        Field::new("opcode_margin_logits", DataType::Float32, true),
        Field::new("v41_whitened_max_lag4_cos", DataType::Float32, true),
        Field::new("h0_pass", DataType::Boolean, true),
        Field::new("payload_preview", DataType::Utf8, false),
        Field::new("obs_preview", DataType::Utf8, false),
        Field::new("actor_path", DataType::Utf8, true),
        Field::new("route_score_domain", DataType::Utf8, true),
        Field::new("emitted_token_id", DataType::Int32, true),
        Field::new("phenomenon_tag", DataType::Utf8, true),
        Field::new("repo_slug", DataType::Utf8, true),
        Field::new("trajectory_role", DataType::Utf8, true),
    ]))
}

/// Canonical 5-column Arrow schema matching `EXPERT_FIRES_ARROW_SCHEMA` in `scripts/inkling_lab/bundle_io.py`.
#[must_use]
pub fn d1_expert_fires_arrow_schema() -> SchemaRef {
    let width = D1_TOP_K_EXPERTS_FIXED_WIDTH as i32;
    Arc::new(Schema::new(vec![
        Field::new("anchor_id", DataType::Int64, false),
        Field::new("visit_idx", DataType::UInt8, false),
        Field::new("layer", DataType::UInt8, false),
        Field::new(
            "top8_ids",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), width),
            false,
        ),
        Field::new(
            "top8_weights",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                width,
            ),
            false,
        ),
    ]))
}

/// Canonical 5-column Arrow schema matching `ATTN_SPANS_ARROW_SCHEMA` in `scripts/inkling_lab/bundle_io.py`.
#[must_use]
pub fn d1_attn_spans_arrow_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("anchor_id", DataType::Int64, false),
        Field::new("visit_idx", DataType::UInt8, false),
        Field::new("head_id", DataType::UInt8, false),
        Field::new("span_kind", DataType::Utf8, false),
        Field::new("attn_mass", DataType::Float32, false),
    ]))
}

/// Enforce `0` `FLOAT[D]` hidden-state vector columns inside Parquet (`exo_v2_3 §1` Invariant #2).
pub fn validate_zero_float_vector_columns(
    schema: &Schema,
    filename: &str,
    allow_top8_weights: bool,
) -> Result<(), InklingCompilerError> {
    for field in schema.fields() {
        let dt = field.data_type();
        let elem_dt_opt = match dt {
            DataType::List(inner)
            | DataType::LargeList(inner)
            | DataType::ListView(inner)
            | DataType::LargeListView(inner) => Some((inner.data_type(), None)),
            DataType::FixedSizeList(inner, width) => Some((inner.data_type(), Some(*width))),
            _ => None,
        };
        if let Some((elem_dt, fixed_w)) = elem_dt_opt {
            if matches!(
                elem_dt,
                DataType::Float16 | DataType::Float32 | DataType::Float64
            ) {
                let is_allowed_top8 = allow_top8_weights
                    && field.name() == "top8_weights"
                    && fixed_w == Some(D1_TOP_K_EXPERTS_FIXED_WIDTH as i32);
                if !is_allowed_top8 {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "validate_zero_float_vector_columns",
                        reason: format!(
                            "Forbidden float-vector column {:?} ({dt:?}) in {filename}: all hidden-state float vectors must reside in states.safetensors",
                            field.name()
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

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
        turn_seqs_vec.push(
            i32::try_from(row.turn_seq).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch::turn_seq",
                reason: format!("turn_seq {} overflows Int32", row.turn_seq),
            })?,
        );
        tok_idxs_vec.push(i32::try_from(row.tok_idx.get()).map_err(|_| {
            InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch::tok_idx",
                reason: format!("tok_idx {} overflows Int32", row.tok_idx),
            }
        })?);
        kv_tokens_vec.push(
            i32::try_from(row.kv_tokens).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "build_anchors_record_batch::kv_tokens",
                reason: format!("kv_tokens {} overflows Int32", row.kv_tokens),
            })?,
        );
        emitted_tids_vec.push(match row.emitted_token_id {
            Some(tid) => Some(i32::try_from(tid.get()).map_err(|_| {
                InklingCompilerError::InvalidSpec {
                    context: "build_anchors_record_batch::emitted_token_id",
                    reason: format!("emitted_token_id {} overflows Int32", tid),
                }
            })?),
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
    let h0_pass: BooleanArray = anchors.iter().map(D1AnchorRecord::effective_h0_pass).collect();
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

fn read_str_at(
    col: &dyn Array,
    row: usize,
    col_name: &str,
    path: &Path,
) -> Result<Option<String>, InklingCompilerError> {
    if col.is_null(row) {
        return Ok(None);
    }
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        return Ok(Some(arr.value(row).to_owned()));
    }
    if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Ok(Some(arr.value(row).to_owned()));
    }
    if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
        return Ok(Some(arr.value(row).to_owned()));
    }
    Err(bundle_io_err(
        path,
        format!(
            "column {col_name:?} expected string type, got {:?}",
            col.data_type()
        ),
    ))
}

fn read_i64_at(
    col: &dyn Array,
    row: usize,
    col_name: &str,
    path: &Path,
) -> Result<Option<i64>, InklingCompilerError> {
    if col.is_null(row) {
        return Ok(None);
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        return Ok(Some(arr.value(row)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        return Ok(Some(i64::from(arr.value(row))));
    }
    Err(bundle_io_err(
        path,
        format!(
            "column {col_name:?} expected Int64, got {:?}",
            col.data_type()
        ),
    ))
}

fn read_i32_at(
    col: &dyn Array,
    row: usize,
    col_name: &str,
    path: &Path,
) -> Result<Option<i32>, InklingCompilerError> {
    if col.is_null(row) {
        return Ok(None);
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        return Ok(Some(arr.value(row)));
    }
    if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        return i32::try_from(arr.value(row))
            .map(Some)
            .map_err(|_| bundle_io_err(path, format!("column {col_name:?} value overflows i32")));
    }
    Err(bundle_io_err(
        path,
        format!(
            "column {col_name:?} expected Int32, got {:?}",
            col.data_type()
        ),
    ))
}

fn read_bool_at(
    col: &dyn Array,
    row: usize,
    col_name: &str,
    path: &Path,
) -> Result<Option<bool>, InklingCompilerError> {
    if col.is_null(row) {
        return Ok(None);
    }
    let arr = col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
        bundle_io_err(
            path,
            format!(
                "column {col_name:?} expected Boolean, got {:?}",
                col.data_type()
            ),
        )
    })?;
    Ok(Some(arr.value(row)))
}

fn read_f32_at(
    col: &dyn Array,
    row: usize,
    col_name: &'static str,
    path: &Path,
) -> Result<Option<f32>, InklingCompilerError> {
    if col.is_null(row) {
        return Ok(None);
    }
    if let Some(arr) = col.as_any().downcast_ref::<Float32Array>() {
        let val = arr.value(row);
        if !val.is_finite() {
            return Err(InklingCompilerError::NonFinite { context: col_name });
        }
        return Ok(Some(val));
    }
    Err(bundle_io_err(
        path,
        format!(
            "column {col_name:?} expected Float32, got {:?}",
            col.data_type()
        ),
    ))
}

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
                ExoRoleStance::parse_flexible(&raw_role).ok_or_else(|| {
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
                        bundle_io_err(
                            path,
                            format!("invalid route_score_domain {raw_dom:?}: {e}"),
                        )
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

            out.push(D1AnchorRecord {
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
