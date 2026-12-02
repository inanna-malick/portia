//! Pure-Rust Apache Arrow/Parquet (`zstd`) schemas, record-batch encoders, atomic writer, and
//! open-FD Parquet readers for `anchors.parquet`, `expert_fires.parquet`, and `attn_spans.parquet`.

mod write_batch;
pub(crate) use write_batch::{
    build_anchors_record_batch, build_attn_spans_record_batch, build_expert_fires_record_batch,
    write_parquet_batch_atomic,
};
mod read_records;
pub use read_records::{
    read_d1_anchors_parquet, read_d1_attn_spans_parquet, read_d1_expert_fires_parquet,
};
pub(crate) use read_records::{
    read_d1_anchors_parquet_from_file, read_d1_attn_spans_parquet_from_file,
    read_d1_expert_fires_parquet_from_file,
};

use super::{
    bundle_io_err, normalize_d1_anchor_kind, normalize_d1_arm_name, parse_and_strip_top8_pairs,
    sibling_tmp_path, validate_inkling_visit_and_layer, D1AttnSpanRecord, D1ExpertFireRecord,
    D1_TOP_K_EXPERTS_FIXED_WIDTH,
};
use crate::{D1AnchorRecord, InklingCompilerError};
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
) -> Result<
    (
        [u8; D1_TOP_K_EXPERTS_FIXED_WIDTH],
        [f32; D1_TOP_K_EXPERTS_FIXED_WIDTH],
    ),
    InklingCompilerError,
> {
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
        Field::new("capture_provenance", DataType::Utf8, true),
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
