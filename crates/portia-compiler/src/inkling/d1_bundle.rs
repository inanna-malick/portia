//! Pure-Rust Apache Arrow/Parquet (`zstd`) + `safetensors` (`bf16`) `D1` bundle reader, writer,
//! natural-key upserter, and `h0_pass` backfiller (`portia_compiler::inkling::d1_bundle`).
//!
//! Matches `scripts/inkling_lab/bundle_io.py` (`portia-exo-bundle-v2.3`) schema-for-schema:
//! - `anchors.parquet`: 28-column `ANCHORS_ARROW_SCHEMA` (`0` float-vector columns; tolerates
//!   22-column base, 26-column Phenomenon Vault, and 28-column `RepoSlug`/`TrajectoryRole` tables on read).
//! - `expert_fires.parquet`: `EXPERT_FIRES_ARROW_SCHEMA` (`FixedSizeList("item", UInt8, 8)` padded
//!   with `255` and `FixedSizeList("item", Float32, 8)` padded with `0.0`).
//! - `attn_spans.parquet`: `ATTN_SPANS_ARROW_SCHEMA`.
//! - `states.safetensors`: `mlp_in` (`BF16 [N_anchors, n_sites, D]`), `resid_post`
//!   (`BF16 [N_anchors, n_sites, D]`), `site_visits` (`I16 [n_sites]`), optional `h_final`
//!   (`BF16 [N_anchors, D]`), and `__metadata__.schema_version = "portia-exo-bundle-v2.3"`.

use super::{
    D1AnchorRecord, HydratedLabStatesBundle, InklingCompilerError, INKLING_HIDDEN_SIZE,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, StringViewArray, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use half::bf16;
use memmap2::MmapOptions;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use portia_core::coords::{RecurrentLoopTopology, VisitStepIndex};
use portia_core::exo::{
    D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, ParquetSafetensorsBundlePaths,
    ProcessExitState, RepoSlug, RouteScoreDomain, TrajectoryRole, WorkspaceMutationState,
};
use portia_core::{
    AnchorId, AnchorParent, ExoRoleStance, ExpertIndex, LayerIndex, TokenId, TokenOffset,
};
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Canonical `.safetensors` `__metadata__["schema_version"]` shared with `bundle_io.py`.
pub const D1_BUNDLE_SCHEMA_VERSION: &str = "portia-exo-bundle-v2.3";

/// Generational seal manifest filename inside `<bundle_dir>/generations/gen_<uuid>/` (`R-8`).
pub const D1_GENERATION_MANIFEST_FILENAME: &str = "generation_manifest.json";
const D1_LOCK_FILENAME: &str = ".d1.lock";
const D1_GENERATIONS_DIRNAME: &str = "generations";
const D1_CURRENT_SYMLINK_NAME: &str = "current";

/// Fixed width for `expert_fires.parquet` router top-k arrays.
pub const D1_TOP_K_EXPERTS_FIXED_WIDTH: usize = 8;

/// Right-padding sentinel for `top8_ids` in `expert_fires.parquet`.
pub const D1_PAD_EXPERT_ID_U8: u8 = 255;

/// Canonical `arm` values accepted in `anchors.parquet`.
pub const D1_VALID_ARMS: [&str; 4] = ["stock", "sham", "patch", "exomonad"];

/// Canonical `anchor_kind` values accepted in `anchors.parquet` (5 decision hinges + 3 Phenomenon Vault kinds).
pub const D1_ALL_BUNDLE_ANCHOR_KINDS: [&str; 8] = [
    "turn_open_think",
    "cot_mid_realization",
    "cot_end_handoff",
    "code_fence_hinge",
    "post_probe_digest",
    "opcode_cursor",
    "k_div_pre_cursor",
    "k_div",
];

static TMP_SEQ_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Per-generation seal manifest written to `<bundle_dir>/generations/gen_<uuid>/generation_manifest.json` (`R-8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct D1GenerationManifest {
    pub schema_version: String,
    pub generation_uuid: String,
    pub n_anchors: usize,
    pub files: BTreeMap<String, String>,
}

/// Resolve `<bundle_dir>/current/` first when sealed generational publication is present,
/// falling back to `<bundle_dir>/` for legacy flat bundles (`R-8`).
#[must_use]
pub fn resolve_d1_bundle_read_paths(bundle_dir: &Path) -> ParquetSafetensorsBundlePaths {
    let cur = bundle_dir.join(D1_CURRENT_SYMLINK_NAME);
    if cur.is_dir() {
        ParquetSafetensorsBundlePaths {
            bundle_dir: bundle_dir.to_path_buf(),
            anchors_parquet: cur.join(ParquetSafetensorsBundlePaths::ANCHORS_FILENAME),
            expert_fires_parquet: cur.join(ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME),
            attn_spans_parquet: cur.join(ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME),
            states_safetensors: cur.join(ParquetSafetensorsBundlePaths::STATES_FILENAME),
        }
    } else {
        ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir)
    }
}

fn inproc_d1_lock_table() -> &'static Mutex<HashMap<PathBuf, &'static Mutex<()>>> {
    static TABLE: OnceLock<Mutex<HashMap<PathBuf, &'static Mutex<()>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

thread_local! {
    static HELD_D1_LOCKS: RefCell<HashMap<PathBuf, usize>> = RefCell::new(HashMap::new());
}

struct D1BundleLockGuard {
    lock_key: PathBuf,
    _inproc_guard: Option<std::sync::MutexGuard<'static, ()>>,
    lock_file: Option<File>,
}

impl Drop for D1BundleLockGuard {
    fn drop(&mut self) {
        let should_unlock = HELD_D1_LOCKS.with(|cell| {
            let mut map = cell.borrow_mut();
            if let Some(depth) = map.get_mut(&self.lock_key) {
                if *depth > 1 {
                    *depth -= 1;
                    return false;
                }
            }
            map.remove(&self.lock_key);
            true
        });
        if should_unlock {
            if let Some(ref f) = self.lock_file {
                let _ = f.unlock();
            }
        }
    }
}

fn acquire_d1_bundle_lock(bundle_dir: &Path) -> Result<D1BundleLockGuard, InklingCompilerError> {
    std::fs::create_dir_all(bundle_dir).map_err(|e| bundle_io_err(bundle_dir, e.to_string()))?;
    let raw_lock = bundle_dir.join(D1_LOCK_FILENAME);
    if !raw_lock.exists() {
        let _ = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&raw_lock);
    }
    let lock_key = std::fs::canonicalize(&raw_lock).unwrap_or(raw_lock.clone());

    let already_held = HELD_D1_LOCKS.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(d) = map.get_mut(&lock_key) {
            *d += 1;
            true
        } else {
            false
        }
    });
    if already_held {
        return Ok(D1BundleLockGuard {
            lock_key,
            _inproc_guard: None,
            lock_file: None,
        });
    }

    let static_mutex: &'static Mutex<()> = {
        let mut tbl = inproc_d1_lock_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tbl.entry(lock_key.clone())
            .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))))
    };
    let inproc_guard = static_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&raw_lock)
        .map_err(|e| bundle_io_err(&raw_lock, format!("opening .d1.lock: {e}")))?;
    lock_file
        .lock()
        .map_err(|e| bundle_io_err(&raw_lock, format!("acquiring flock on .d1.lock: {e}")))?;

    HELD_D1_LOCKS.with(|cell| {
        cell.borrow_mut().insert(lock_key.clone(), 1);
    });

    Ok(D1BundleLockGuard {
        lock_key,
        _inproc_guard: Some(inproc_guard),
        lock_file: Some(lock_file),
    })
}

fn generate_generation_uuid_hex() -> String {
    let mut bytes = [0u8; 16];
    let mut filled = false;
    if let Ok(mut urandom) = File::open("/dev/urandom") {
        if urandom.read_exact(&mut bytes).is_ok() {
            filled = true;
        }
    }
    if !filled {
        let mut h = Sha256::new();
        h.update(std::process::id().to_le_bytes());
        h.update(TMP_SEQ_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        if let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            h.update(dur.as_nanos().to_le_bytes());
        }
        let digest = h.finalize();
        bytes.copy_from_slice(&digest[..16]);
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut out = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn fsync_dir_best_effort(dir: &Path) {
    if let Ok(f) = File::open(dir) {
        let _ = f.sync_all();
    }
}

fn sha256_hex_file(path: &Path) -> Result<String, InklingCompilerError> {
    let mut f = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn hardlink_or_copy_atomic(src: &Path, dest: &Path) -> Result<(), InklingCompilerError> {
    let tmp = sibling_tmp_path(dest);
    let _ = std::fs::remove_file(&tmp);
    if std::fs::hard_link(src, &tmp).is_err() {
        std::fs::copy(src, &tmp).map_err(|e| {
            bundle_io_err(
                dest,
                format!("copying {} -> {}: {e}", src.display(), tmp.display()),
            )
        })?;
        if let Ok(f) = OpenOptions::new().write(true).open(&tmp) {
            let _ = f.sync_all();
        }
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        bundle_io_err(
            dest,
            format!("renaming {} -> {}: {e}", tmp.display(), dest.display()),
        )
    })
}

fn bundle_io_err(path: &Path, detail: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::SkeletonIo {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

fn sibling_tmp_path(dest: &Path) -> std::path::PathBuf {
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("bundle.artifact");
    let seq = TMP_SEQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tid = format!("{:?}", std::thread::current().id());
    let tid_digits: String = tid.chars().filter(char::is_ascii_alphanumeric).collect();
    dest.with_file_name(format!(
        ".{file_name}.tmp.{}.{tid_digits}.{seq}",
        std::process::id()
    ))
}

/// Normalize `anchor_kind` (`"post_probe_turn"` -> `"post_probe_digest"`) and parse into [`D1AnchorKind`].
pub fn normalize_d1_anchor_kind(raw: &str) -> Result<D1AnchorKind, InklingCompilerError> {
    raw.parse::<D1AnchorKind>()
        .map_err(|_| InklingCompilerError::InvalidSpec {
            context: "normalize_d1_anchor_kind",
            reason: format!(
                "invalid anchor_kind {raw:?}; expected one of {D1_ALL_BUNDLE_ANCHOR_KINDS:?}"
            ),
        })
}

/// Validate strict `arm` taxonomy (`stock | sham | patch | exomonad`) into [`D1ExperimentArm`].
pub fn normalize_d1_arm_name(raw: &str) -> Result<D1ExperimentArm, InklingCompilerError> {
    raw.parse::<D1ExperimentArm>()
        .map_err(|_| InklingCompilerError::InvalidSpec {
            context: "normalize_d1_arm_name",
            reason: format!("invalid arm {raw:?}; expected one of {D1_VALID_ARMS:?}"),
        })
}

fn validate_inkling_visit_and_layer(
    visit_idx: VisitStepIndex,
    layer: Option<LayerIndex>,
    context: &'static str,
) -> Result<(), InklingCompilerError> {
    let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    let max_visits = topo.total_visit_steps();
    if visit_idx.get() >= max_visits {
        return Err(InklingCompilerError::InvalidSpec {
            context,
            reason: format!(
                "visit_idx={} out of 0..{max_visits} INKLING_2_MINI_3PASS bounds",
                visit_idx.get()
            ),
        });
    }
    if let Some(lyr) = layer {
        let max_layers = topo.total_physical_layers();
        if lyr.get() >= max_layers {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!(
                    "layer={} out of 0..{max_layers} INKLING_2_MINI_3PASS bounds",
                    lyr.get()
                ),
            });
        }
    }
    Ok(())
}

fn parse_and_strip_top8_pairs(
    raw_ids: &[u8],
    raw_weights: &[f32],
    context: &'static str,
) -> Result<(Vec<ExpertIndex>, Vec<f32>), InklingCompilerError> {
    if raw_ids.len() != raw_weights.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context,
            expected: raw_ids.len(),
            actual: raw_weights.len(),
        });
    }
    if raw_ids.len() > D1_TOP_K_EXPERTS_FIXED_WIDTH {
        return Err(InklingCompilerError::InvalidSpec {
            context,
            reason: format!(
                "top8 length {} exceeds fixed width {D1_TOP_K_EXPERTS_FIXED_WIDTH}",
                raw_ids.len()
            ),
        });
    }
    let mut ids = Vec::with_capacity(raw_ids.len());
    let mut weights = Vec::with_capacity(raw_weights.len());
    for (&raw_id, &w) in raw_ids.iter().zip(raw_weights.iter()) {
        if !w.is_finite() {
            return Err(InklingCompilerError::NonFinite { context });
        }
        if raw_id == D1_PAD_EXPERT_ID_U8 {
            continue;
        }
        if raw_id >= ExpertIndex::INKLING_BASE_EXPERT_COUNT {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!(
                    "expert_id={raw_id} out of Inkling base range 0..{} (and != {D1_PAD_EXPERT_ID_U8} pad sentinel)",
                    ExpertIndex::INKLING_BASE_EXPERT_COUNT
                ),
            });
        }
        if let Some(eid) = ExpertIndex::from_parquet_u8(raw_id) {
            ids.push(eid);
            weights.push(w);
        }
    }
    Ok((ids, weights))
}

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

#[derive(Deserialize)]
struct RawD1ExpertFireRecordWire {
    anchor_id: AnchorId,
    visit_idx: VisitStepIndex,
    layer: LayerIndex,
    top8_ids: Vec<u8>,
    top8_weights: Vec<f32>,
}

/// Single `(anchor_id, visit_idx, layer)` router top-8 row in `expert_fires.parquet`.
///
/// JSON/serde [`Deserialize`] strips `255` right-pad sentinels cleanly into `Vec<ExpertIndex>`,
/// rejects out-of-range non-`255` expert indices (`>= 128 && != 255`), rejects non-finite weights,
/// and enforces `visit_idx < 48` & `layer < 24` (`RecurrentLoopTopology::INKLING_2_MINI_3PASS`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct D1ExpertFireRecord {
    pub anchor_id: AnchorId,
    pub visit_idx: VisitStepIndex,
    pub layer: LayerIndex,
    pub top8_ids: Vec<ExpertIndex>,
    pub top8_weights: Vec<f32>,
}

impl<'de> Deserialize<'de> for D1ExpertFireRecord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawD1ExpertFireRecordWire::deserialize(deserializer)?;
        validate_inkling_visit_and_layer(
            raw.visit_idx,
            Some(raw.layer),
            "D1ExpertFireRecord::deserialize",
        )
        .map_err(serde::de::Error::custom)?;
        let (top8_ids, top8_weights) = parse_and_strip_top8_pairs(
            &raw.top8_ids,
            &raw.top8_weights,
            "D1ExpertFireRecord::deserialize",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self {
            anchor_id: raw.anchor_id,
            visit_idx: raw.visit_idx,
            layer: raw.layer,
            top8_ids,
            top8_weights,
        })
    }
}

#[derive(Deserialize)]
struct RawD1AttnSpanRecordWire {
    anchor_id: AnchorId,
    visit_idx: VisitStepIndex,
    head_id: u8,
    span_kind: String,
    attn_mass: f32,
}

/// Single `(anchor_id, visit_idx, head_id, span_kind)` Global-hub row in `attn_spans.parquet`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct D1AttnSpanRecord {
    pub anchor_id: AnchorId,
    pub visit_idx: VisitStepIndex,
    pub head_id: u8,
    pub span_kind: String,
    pub attn_mass: f32,
}

impl<'de> Deserialize<'de> for D1AttnSpanRecord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawD1AttnSpanRecordWire::deserialize(deserializer)?;
        validate_inkling_visit_and_layer(raw.visit_idx, None, "D1AttnSpanRecord::deserialize")
            .map_err(serde::de::Error::custom)?;
        if !raw.attn_mass.is_finite() {
            return Err(serde::de::Error::custom(format!(
                "non-finite attn_mass={} in D1AttnSpanRecord",
                raw.attn_mass
            )));
        }
        Ok(Self {
            anchor_id: raw.anchor_id,
            visit_idx: raw.visit_idx,
            head_id: raw.head_id,
            span_kind: raw.span_kind,
            attn_mass: raw.attn_mass,
        })
    }
}

/// Raw `bfloat16` activation payload written to or read from `states.safetensors`.
#[derive(Debug, Clone, PartialEq)]
pub struct D1StatesTensors {
    pub site_visits: Vec<i16>,
    pub n_anchors: usize,
    pub hidden_size: usize,
    pub mlp_in_bf16: Vec<bf16>,
    pub resid_post_bf16: Vec<bf16>,
    pub h_final_bf16: Option<Vec<bf16>>,
    pub extra_metadata: BTreeMap<String, String>,
}

impl D1StatesTensors {
    /// Construct validated `BF16` state tensors from `f32` slices (`[n_anchors, n_sites, hidden_size]`).
    pub fn from_f32_slices(
        site_visits: Vec<i16>,
        n_anchors: usize,
        hidden_size: usize,
        mlp_in: &[f32],
        resid_post: &[f32],
        h_final: Option<&[f32]>,
    ) -> Result<Self, InklingCompilerError> {
        if site_visits.is_empty() || hidden_size == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::from_f32_slices",
                reason: "site_visits must be non-empty and hidden_size >= 1".to_string(),
            });
        }
        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
        for &sv in &site_visits {
            if sv < 0 || sv >= max_visits {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "D1StatesTensors::site_visits",
                    reason: format!("site_visits entry {sv} out of range 0..{max_visits}"),
                });
            }
        }
        let expected_len = n_anchors * site_visits.len() * hidden_size;
        if mlp_in.len() != expected_len || resid_post.len() != expected_len {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::from_f32_slices",
                expected: expected_len,
                actual: mlp_in.len().min(resid_post.len()),
            });
        }
        if mlp_in.iter().any(|v| !v.is_finite()) || resid_post.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "D1StatesTensors::from_f32_slices",
            });
        }
        let h_final_bf16 = match h_final {
            Some(hf) => {
                if hf.len() != n_anchors * hidden_size {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final",
                        expected: n_anchors * hidden_size,
                        actual: hf.len(),
                    });
                }
                if hf.iter().any(|v| !v.is_finite()) {
                    return Err(InklingCompilerError::NonFinite {
                        context: "D1StatesTensors::h_final",
                    });
                }
                Some(hf.iter().copied().map(bf16::from_f32).collect())
            }
            None => None,
        };
        Ok(Self {
            site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16: mlp_in.iter().copied().map(bf16::from_f32).collect(),
            resid_post_bf16: resid_post.iter().copied().map(bf16::from_f32).collect(),
            h_final_bf16,
            extra_metadata: BTreeMap::new(),
        })
    }

    /// Construct zero-initialized `BF16` state tensors (`[n_anchors, n_sites, hidden_size]`).
    pub fn zeros(
        site_visits: Vec<i16>,
        n_anchors: usize,
        hidden_size: usize,
    ) -> Result<Self, InklingCompilerError> {
        let len = n_anchors * site_visits.len() * hidden_size;
        Self::from_f32_slices(
            site_visits,
            n_anchors,
            hidden_size,
            &vec![0.0_f32; len],
            &vec![0.0_f32; len],
            None,
        )
    }

    /// Truncate trailing anchor rows down to `max_anchors` in-place.
    pub fn truncate_anchors(&mut self, max_anchors: usize) {
        if max_anchors < self.n_anchors {
            let stride = self.site_visits.len() * self.hidden_size;
            self.mlp_in_bf16.truncate(max_anchors * stride);
            self.resid_post_bf16.truncate(max_anchors * stride);
            if let Some(ref mut hf) = self.h_final_bf16 {
                hf.truncate(max_anchors * self.hidden_size);
            }
            self.n_anchors = max_anchors;
        }
    }

    /// Read raw `BF16` tensors and `__metadata__` losslessly from an existing `states.safetensors`.
    pub fn read_from_safetensors_path(path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
        let meta = file
            .metadata()
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        if meta.len() == 0 {
            return Err(bundle_io_err(path, "empty states.safetensors"));
        }
        // SAFETY: Read-only mapping of an immutable states.safetensors file scoped strictly to this function.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        let (_, hdr_meta) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| bundle_io_err(path, format!("reading safetensors metadata: {e}")))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| bundle_io_err(path, format!("deserializing safetensors: {e}")))?;

        let mut extra_metadata = BTreeMap::new();
        if let Some(m) = hdr_meta.metadata() {
            for (k, v) in m {
                extra_metadata.insert(k.clone(), v.clone());
            }
        }

        let sv_view = st
            .tensor("site_visits")
            .map_err(|e| bundle_io_err(path, format!("missing `site_visits`: {e}")))?;
        if sv_view.dtype() != Dtype::I16 || sv_view.shape().len() != 1 || sv_view.shape()[0] == 0 {
            return Err(bundle_io_err(
                path,
                format!(
                    "expected 1D non-empty I16 `site_visits`, got {:?} {:?}",
                    sv_view.dtype(),
                    sv_view.shape()
                ),
            ));
        }
        let n_sites = sv_view.shape()[0];
        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
        let mut site_visits = Vec::with_capacity(n_sites);
        for chunk in sv_view.data().chunks_exact(2) {
            let sv = i16::from_le_bytes([chunk[0], chunk[1]]);
            if sv < 0 || sv >= max_visits {
                return Err(bundle_io_err(
                    path,
                    format!("site_visits entry {sv} out of range 0..{max_visits}"),
                ));
            }
            site_visits.push(sv);
        }

        let mlp_view = st
            .tensor("mlp_in")
            .map_err(|e| bundle_io_err(path, format!("missing `mlp_in`: {e}")))?;
        let res_view = st
            .tensor("resid_post")
            .map_err(|e| bundle_io_err(path, format!("missing `resid_post`: {e}")))?;
        if mlp_view.shape().len() != 3
            || mlp_view.shape() != res_view.shape()
            || mlp_view.shape()[1] != n_sites
        {
            return Err(bundle_io_err(
                path,
                format!(
                    "mismatched 3D shapes: mlp_in={:?}, resid_post={:?}, n_sites={n_sites}",
                    mlp_view.shape(),
                    res_view.shape()
                ),
            ));
        }
        let n_anchors = mlp_view.shape()[0];
        let hidden_size = mlp_view.shape()[2];
        if hidden_size == 0 {
            return Err(bundle_io_err(path, "hidden_size must be >= 1"));
        }

        let decode_bf16_vec = |view: &TensorView<'_>, ctx: &'static str| -> Result<Vec<bf16>, InklingCompilerError> {
            match view.dtype() {
                Dtype::BF16 => {
                    let mut out = Vec::with_capacity(view.data().len() / 2);
                    for c in view.data().chunks_exact(2) {
                        let val = bf16::from_bits(u16::from_le_bytes([c[0], c[1]]));
                        if !val.to_f32().is_finite() {
                            return Err(InklingCompilerError::NonFinite { context: ctx });
                        }
                        out.push(val);
                    }
                    Ok(out)
                }
                Dtype::F32 => {
                    let mut out = Vec::with_capacity(view.data().len() / 4);
                    for c in view.data().chunks_exact(4) {
                        let val = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if !val.is_finite() {
                            return Err(InklingCompilerError::NonFinite { context: ctx });
                        }
                        out.push(bf16::from_f32(val));
                    }
                    Ok(out)
                }
                other => Err(bundle_io_err(
                    path,
                    format!("unsupported dtype {other:?} in {ctx}"),
                )),
            }
        };

        let mlp_in_bf16 = decode_bf16_vec(&mlp_view, "D1StatesTensors::mlp_in")?;
        let resid_post_bf16 = decode_bf16_vec(&res_view, "D1StatesTensors::resid_post")?;
        let h_final_bf16 = if let Ok(hf_view) = st.tensor("h_final") {
            if hf_view.shape() != [n_anchors, hidden_size] {
                return Err(bundle_io_err(
                    path,
                    format!("invalid `h_final` shape {:?}", hf_view.shape()),
                ));
            }
            Some(decode_bf16_vec(&hf_view, "D1StatesTensors::h_final")?)
        } else {
            None
        };

        Ok(Self {
            site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16,
            resid_post_bf16,
            h_final_bf16,
            extra_metadata,
        })
    }
}

/// Incoming anchor row for [`append_or_upsert_d1_bundle`], preserving optional `requested_anchor_id`
/// and signed `parent_anchor_id` (such as `-1` sentinel parent links) for `id_remap` resolution.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct D1IncomingAnchor {
    pub requested_anchor_id: Option<i64>,
    pub parent_anchor_id: Option<i64>,
    pub run_id: Option<String>,
    pub task_id: Option<String>,
    pub arm: Option<String>,
    pub habitat: Option<String>,
    pub actor_id: Option<String>,
    pub role_stance: Option<String>,
    pub turn_seq: Option<i32>,
    pub anchor_kind: Option<String>,
    pub tok_idx: Option<i32>,
    pub channel: Option<String>,
    pub exit_code: Option<i32>,
    pub mutated: Option<bool>,
    pub bounced: Option<bool>,
    pub kv_tokens: Option<i32>,
    pub orient_entropy_nats: Option<f32>,
    pub opcode_margin_logits: Option<f32>,
    pub v41_whitened_max_lag4_cos: Option<f32>,
    pub h0_pass: Option<bool>,
    pub payload_preview: Option<String>,
    pub obs_preview: Option<String>,
    pub actor_path: Option<String>,
    pub route_score_domain: Option<String>,
    pub emitted_token_id: Option<i32>,
    pub phenomenon_tag: Option<String>,
    pub repo_slug: Option<String>,
    pub trajectory_role: Option<String>,
}

impl TryFrom<&D1AnchorRecord> for D1IncomingAnchor {
    type Error = InklingCompilerError;

    fn try_from(rec: &D1AnchorRecord) -> Result<Self, Self::Error> {
        let turn_seq = i32::try_from(rec.turn_seq).map_err(|_| InklingCompilerError::InvalidSpec {
            context: "D1IncomingAnchor::try_from::turn_seq",
            reason: format!("turn_seq {} overflows Int32", rec.turn_seq),
        })?;
        let tok_idx =
            i32::try_from(rec.tok_idx.get()).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::try_from::tok_idx",
                reason: format!("tok_idx {} overflows Int32", rec.tok_idx),
            })?;
        let kv_tokens =
            i32::try_from(rec.kv_tokens).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::try_from::kv_tokens",
                reason: format!("kv_tokens {} overflows Int32", rec.kv_tokens),
            })?;
        let emitted_token_id = match rec.emitted_token_id {
            Some(t) => Some(i32::try_from(t.get()).map_err(|_| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::try_from::emitted_token_id",
                    reason: format!("emitted_token_id {} overflows Int32", t),
                }
            })?),
            None => None,
        };
        Ok(Self {
            requested_anchor_id: Some(rec.anchor_id.as_i64()),
            parent_anchor_id: rec.parent_anchor_id.to_optional_i64(),
            run_id: Some(rec.run_id.clone()),
            task_id: Some(rec.task_id.clone()),
            arm: Some(rec.arm.as_str().to_string()),
            habitat: Some(rec.habitat.clone()),
            actor_id: Some(rec.actor_id.clone()),
            role_stance: Some(rec.role_stance.as_str().to_string()),
            turn_seq: Some(turn_seq),
            anchor_kind: Some(rec.anchor_kind.as_str().to_string()),
            tok_idx: Some(tok_idx),
            channel: Some(rec.channel.clone()),
            exit_code: rec.exit_code(),
            mutated: rec.mutated(),
            bounced: Some(rec.bounced),
            kv_tokens: Some(kv_tokens),
            orient_entropy_nats: rec.orient_entropy_nats,
            opcode_margin_logits: rec.opcode_margin_logits,
            v41_whitened_max_lag4_cos: rec.v41_whitened_max_lag4_cos,
            h0_pass: rec.effective_h0_pass(),
            payload_preview: Some(rec.payload_preview.clone()),
            obs_preview: Some(rec.obs_preview.clone()),
            actor_path: rec.actor_path.clone(),
            route_score_domain: rec
                .route_score_domain
                .as_ref()
                .map(RouteScoreDomain::to_wire_string),
            emitted_token_id,
            phenomenon_tag: rec.phenomenon_tag.clone(),
            repo_slug: rec.repo_slug.as_ref().map(|s| s.as_str().to_string()),
            trajectory_role: Some(rec.trajectory_role.to_wire_string()),
        })
    }
}

impl D1IncomingAnchor {
    /// Parse a JSON object matching `bundle_io.py:append-json` wire format, failing closed
    /// on out-of-range integers, wrong value types, or non-finite floats.
    pub fn from_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = val.as_object().ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "D1IncomingAnchor::from_json_value",
            reason: "expected JSON object for anchor row".to_string(),
        })?;
        let get_i64 = |k: &'static str| -> Result<Option<i64>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v.as_i64().map(Some).ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: k,
                    reason: format!("expected i64 for `{k}`, got {v}"),
                }),
            }
        };
        let get_i32 = |k: &'static str| -> Result<Option<i32>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let i = v.as_i64().ok_or_else(|| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("expected integer for `{k}`, got {v}"),
                    })?;
                    let c = i32::try_from(i).map_err(|_| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("`{k}` value {i} out of Int32 range"),
                    })?;
                    Ok(Some(c))
                }
            }
        };
        let get_f32 = |k: &'static str| -> Result<Option<f32>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let f = v.as_f64().ok_or_else(|| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("expected float for `{k}`, got {v}"),
                    })? as f32;
                    if !f.is_finite() {
                        return Err(InklingCompilerError::NonFinite { context: k });
                    }
                    Ok(Some(f))
                }
            }
        };
        let get_bool = |k: &'static str| -> Result<Option<bool>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v.as_bool().map(Some).ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: k,
                    reason: format!("expected bool for `{k}`, got {v}"),
                }),
            }
        };
        let get_str = |k: &'static str| -> Result<Option<String>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v
                    .as_str()
                    .map(|s| Some(s.to_owned()))
                    .ok_or_else(|| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("expected string for `{k}`, got {v}"),
                    }),
            }
        };
        let get_nonempty_str = |k: &'static str| -> Result<Option<String>, InklingCompilerError> {
            Ok(get_str(k)?.filter(|s| !s.is_empty()))
        };

        let run_id = match get_nonempty_str("run_id")? {
            Some(r) => Some(r),
            None => get_nonempty_str("episode_id")?,
        };
        let turn_seq = match get_i32("turn_seq")? {
            Some(t) => Some(t),
            None => get_i32("turn_id")?,
        };

        Ok(Self {
            requested_anchor_id: get_i64("anchor_id")?,
            parent_anchor_id: get_i64("parent_anchor_id")?,
            run_id,
            task_id: get_str("task_id")?,
            arm: get_str("arm")?,
            habitat: get_str("habitat")?,
            actor_id: get_str("actor_id")?,
            role_stance: get_str("role_stance")?,
            turn_seq,
            anchor_kind: get_str("anchor_kind")?,
            tok_idx: get_i32("tok_idx")?,
            channel: get_str("channel")?,
            exit_code: get_i32("exit_code")?,
            mutated: get_bool("mutated")?,
            bounced: get_bool("bounced")?,
            kv_tokens: get_i32("kv_tokens")?,
            orient_entropy_nats: get_f32("orient_entropy_nats")?,
            opcode_margin_logits: get_f32("opcode_margin_logits")?,
            v41_whitened_max_lag4_cos: get_f32("v41_whitened_max_lag4_cos")?,
            h0_pass: get_bool("h0_pass")?,
            payload_preview: get_str("payload_preview")?,
            obs_preview: get_str("obs_preview")?,
            actor_path: get_nonempty_str("actor_path")?,
            route_score_domain: get_nonempty_str("route_score_domain")?,
            emitted_token_id: get_i32("emitted_token_id")?,
            phenomenon_tag: get_nonempty_str("phenomenon_tag")?,
            repo_slug: get_nonempty_str("repo_slug")?,
            trajectory_role: get_nonempty_str("trajectory_role")?,
        })
    }

    fn apply_upsert_onto(&self, target: &mut D1AnchorRecord) -> Result<(), InklingCompilerError> {
        if let Some(pid) = self.parent_anchor_id {
            let p_aid = AnchorId::try_from(pid).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::parent_anchor_id",
                reason: format!("negative parent_anchor_id={pid} after remapping"),
            })?;
            target.parent_anchor_id = AnchorParent::ChildOf(p_aid);
        }
        if let Some(ref v) = self.run_id {
            if !v.is_empty() {
                target.run_id.clone_from(v);
            }
        }
        if let Some(ref v) = self.task_id {
            if !v.is_empty() {
                target.task_id.clone_from(v);
            }
        }
        if let Some(ref v) = self.arm {
            target.arm = normalize_d1_arm_name(v)?;
        }
        if let Some(ref v) = self.habitat {
            if !v.is_empty() {
                target.habitat.clone_from(v);
            }
        }
        if let Some(ref v) = self.actor_id {
            if !v.is_empty() {
                target.actor_id.clone_from(v);
            }
        }
        if let Some(ref v) = self.role_stance {
            if !v.is_empty() {
                target.role_stance = ExoRoleStance::parse_flexible(v).ok_or_else(|| {
                    InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::role_stance",
                        reason: format!("invalid role_stance {v:?}"),
                    }
                })?;
            }
        }
        if let Some(v) = self.turn_seq {
            target.turn_seq = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::turn_seq",
                reason: format!("negative turn_seq={v}"),
            })?;
        }
        if let Some(ref v) = self.anchor_kind {
            if !v.is_empty() {
                target.anchor_kind = normalize_d1_anchor_kind(v)?;
            }
        }
        if let Some(v) = self.tok_idx {
            target.tok_idx =
                TokenOffset::try_from(i64::from(v)).map_err(|_| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::tok_idx",
                    reason: format!("negative tok_idx={v}"),
                })?;
        }
        if let Some(ref v) = self.channel {
            if !v.is_empty() {
                target.channel.clone_from(v);
            }
        }
        if let Some(ec) = self.exit_code {
            target.process_exit = ProcessExitState::Exited(ec);
        }
        if let Some(m) = self.mutated {
            target.tree_mutation = WorkspaceMutationState::from_optional_bool(Some(m));
        }
        if let Some(v) = self.bounced {
            target.bounced = v;
        }
        if let Some(v) = self.kv_tokens {
            target.kv_tokens = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::kv_tokens",
                reason: format!("negative kv_tokens={v}"),
            })?;
        }
        if let Some(v) = self.orient_entropy_nats {
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "D1IncomingAnchor::orient_entropy_nats",
                });
            }
            target.orient_entropy_nats = Some(v);
        }
        if let Some(v) = self.opcode_margin_logits {
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "D1IncomingAnchor::opcode_margin_logits",
                });
            }
            target.opcode_margin_logits = Some(v);
        }
        if let Some(v) = self.v41_whitened_max_lag4_cos {
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "D1IncomingAnchor::v41_whitened_max_lag4_cos",
                });
            }
            target.v41_whitened_max_lag4_cos = Some(v);
        }
        if let Some(v) = self.h0_pass {
            target.set_h0_pass(Some(v));
        }
        if let Some(ref v) = self.payload_preview {
            if !v.is_empty() {
                target.payload_preview.clone_from(v);
            }
        }
        if let Some(ref v) = self.obs_preview {
            if !v.is_empty() {
                target.obs_preview.clone_from(v);
            }
        }
        if let Some(ref v) = self.actor_path {
            if !v.is_empty() {
                target.actor_path = Some(v.clone());
            }
        }
        if let Some(ref v) = self.route_score_domain {
            if !v.is_empty() {
                target.route_score_domain = Some(
                    v.parse::<RouteScoreDomain>()
                        .map_err(|e| InklingCompilerError::InvalidSpec {
                            context: "D1IncomingAnchor::route_score_domain",
                            reason: e.to_string(),
                        })?,
                );
            }
        }
        if let Some(v) = self.emitted_token_id {
            let tid = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::emitted_token_id",
                reason: format!("negative emitted_token_id={v}"),
            })?;
            target.emitted_token_id = Some(TokenId::new(tid));
        }
        if let Some(ref v) = self.phenomenon_tag {
            if !v.is_empty() {
                target.phenomenon_tag = Some(v.clone());
            }
        }
        if let Some(ref v) = self.repo_slug {
            if !v.trim().is_empty() {
                target.repo_slug = Some(RepoSlug::try_new(v).map_err(|e| {
                    InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::repo_slug",
                        reason: e.to_string(),
                    }
                })?);
            }
        }
        if let Some(ref v) = self.trajectory_role {
            if !v.trim().is_empty() {
                target.trajectory_role = v.parse::<TrajectoryRole>().map_err(|e| {
                    InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::trajectory_role",
                        reason: e.to_string(),
                    }
                })?;
            }
        }
        Ok(())
    }

    fn into_record_with_id(
        self,
        assigned_id: usize,
        id_remap: &HashMap<i64, usize>,
    ) -> Result<D1AnchorRecord, InklingCompilerError> {
        let parent_anchor_id = match self.parent_anchor_id {
            None => AnchorParent::Root,
            Some(raw_pid) => {
                let mapped = if let Some(&remapped) = id_remap.get(&raw_pid) {
                    remapped
                } else {
                    usize::try_from(raw_pid).map_err(|_| InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::parent_anchor_id",
                        reason: format!(
                            "unresolved negative parent_anchor_id={raw_pid} at anchor_id={assigned_id}"
                        ),
                    })?
                };
                if mapped == assigned_id {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::parent_anchor_id",
                        reason: format!(
                            "anchor_id={assigned_id} cannot have self-referential parent_anchor_id"
                        ),
                    });
                }
                AnchorParent::ChildOf(AnchorId::new(mapped as u64))
            }
        };
        let run_id = self
            .run_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_string());
        let task_id = self.task_id.ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "D1IncomingAnchor::task_id",
            reason: "missing required `task_id` on anchor record".to_string(),
        })?;
        let arm = match self.arm {
            Some(ref raw_arm) => normalize_d1_arm_name(raw_arm)?,
            None => D1ExperimentArm::Stock,
        };
        let habitat = self.habitat.unwrap_or_else(|| "swe".to_string());
        let actor_id = self
            .actor_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "root".to_string());
        let role_raw = self
            .role_stance
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "implementer".to_string());
        let role_stance = ExoRoleStance::parse_flexible(&role_raw).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::role_stance",
                reason: format!("invalid role_stance {role_raw:?}"),
            }
        })?;
        let raw_turn = self.turn_seq.unwrap_or(0);
        let turn_seq = u32::try_from(raw_turn).map_err(|_| InklingCompilerError::InvalidSpec {
            context: "D1IncomingAnchor::turn_seq",
            reason: format!("negative turn_seq={raw_turn}"),
        })?;
        let anchor_kind =
            normalize_d1_anchor_kind(self.anchor_kind.as_deref().unwrap_or("cot_end_handoff"))?;
        let raw_tok = self.tok_idx.unwrap_or(0);
        let tok_idx = TokenOffset::try_from(i64::from(raw_tok)).map_err(|_| {
            InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::tok_idx",
                reason: format!("negative tok_idx={raw_tok}"),
            }
        })?;
        let channel = self
            .channel
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "content_text".to_string());
        let raw_kv = self.kv_tokens.unwrap_or(0);
        let kv_tokens = u32::try_from(raw_kv).map_err(|_| InklingCompilerError::InvalidSpec {
            context: "D1IncomingAnchor::kv_tokens",
            reason: format!("negative kv_tokens={raw_kv}"),
        })?;
        for (ctx, val) in [
            ("D1IncomingAnchor::orient_entropy_nats", self.orient_entropy_nats),
            ("D1IncomingAnchor::opcode_margin_logits", self.opcode_margin_logits),
            ("D1IncomingAnchor::v41_whitened_max_lag4_cos", self.v41_whitened_max_lag4_cos),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite { context: ctx });
                }
            }
        }
        let route_score_domain = match self.route_score_domain.filter(|s| !s.trim().is_empty()) {
            Some(s) => Some(s.parse::<RouteScoreDomain>().map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::route_score_domain",
                    reason: e.to_string(),
                }
            })?),
            None => None,
        };
        let emitted_token_id = match self.emitted_token_id {
            Some(v) => {
                let tid = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::emitted_token_id",
                    reason: format!("negative emitted_token_id={v}"),
                })?;
                Some(TokenId::new(tid))
            }
            None => None,
        };

        let repo_slug = match self.repo_slug.filter(|s| !s.trim().is_empty()) {
            Some(raw_slug) => Some(RepoSlug::try_new(&raw_slug).map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::repo_slug",
                    reason: e.to_string(),
                }
            })?),
            None => None,
        };
        let trajectory_role = match self.trajectory_role.filter(|s| !s.trim().is_empty()) {
            Some(raw_role) => raw_role.parse::<TrajectoryRole>().map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::trajectory_role",
                    reason: e.to_string(),
                }
            })?,
            None => TrajectoryRole::PrimaryEpisode,
        };

        Ok(D1AnchorRecord {
            anchor_id: AnchorId::new(assigned_id as u64),
            parent_anchor_id,
            run_id,
            task_id,
            arm,
            habitat,
            actor_id,
            role_stance,
            turn_seq,
            anchor_kind,
            tok_idx,
            channel,
            process_exit: ProcessExitState::from_optional_i32(self.exit_code),
            tree_mutation: WorkspaceMutationState::from_optional_bool(self.mutated),
            episode_verdict: EpisodeH0Verdict::from_optional_bool(self.h0_pass),
            bounced: self.bounced.unwrap_or(false),
            kv_tokens,
            orient_entropy_nats: self.orient_entropy_nats,
            opcode_margin_logits: self.opcode_margin_logits,
            v41_whitened_max_lag4_cos: self.v41_whitened_max_lag4_cos,
            payload_preview: self.payload_preview.unwrap_or_default(),
            obs_preview: self.obs_preview.unwrap_or_default(),
            actor_path: self.actor_path.filter(|s| !s.is_empty()),
            route_score_domain,
            emitted_token_id,
            phenomenon_tag: self.phenomenon_tag.filter(|s| !s.is_empty()),
            repo_slug,
            trajectory_role,
        })
    }
}

/// Incoming `expert_fires` row with signed `anchor_id` before `id_remap` resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct D1IncomingExpertFire {
    pub anchor_id: i64,
    pub visit_idx: VisitStepIndex,
    pub layer: LayerIndex,
    pub top8_ids: Vec<ExpertIndex>,
    pub top8_weights: Vec<f32>,
}

impl D1IncomingExpertFire {
    pub fn from_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = val.as_object().ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "D1IncomingExpertFire::from_json_value",
            reason: "expected JSON object for expert_fire".to_string(),
        })?;
        let anchor_id = obj
            .get("anchor_id")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::anchor_id",
                reason: "missing `anchor_id`".to_string(),
            })?;
        let visit_u8 = obj
            .get("visit_idx")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::visit_idx",
                reason: "invalid u8 `visit_idx`".to_string(),
            })?;
        let layer_u8 = obj
            .get("layer")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::layer",
                reason: "invalid u8 `layer`".to_string(),
            })?;
        let visit_idx = VisitStepIndex::new(usize::from(visit_u8));
        let layer = LayerIndex::new(usize::from(layer_u8));
        validate_inkling_visit_and_layer(
            visit_idx,
            Some(layer),
            "D1IncomingExpertFire::from_json_value",
        )?;
        let ids_arr = obj
            .get("top8_ids")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::top8_ids",
                reason: "missing `top8_ids` array".to_string(),
            })?;
        let weights_arr = obj
            .get("top8_weights")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::top8_weights",
                reason: "missing `top8_weights` array".to_string(),
            })?;
        if ids_arr.len() != weights_arr.len() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1IncomingExpertFire::top8",
                expected: ids_arr.len(),
                actual: weights_arr.len(),
            });
        }
        let mut raw_ids = Vec::with_capacity(ids_arr.len());
        let mut raw_weights = Vec::with_capacity(weights_arr.len());
        for (id_item, w_item) in ids_arr.iter().zip(weights_arr.iter()) {
            let v = id_item
                .as_u64()
                .and_then(|x| u8::try_from(x).ok())
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingExpertFire::top8_ids",
                    reason: format!("expert_id {id_item} out of uint8 range 0..=255"),
                })?;
            let w = w_item
                .as_f64()
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingExpertFire::top8_weights",
                    reason: format!("invalid float weight {w_item}"),
                })? as f32;
            raw_ids.push(v);
            raw_weights.push(w);
        }
        let (top8_ids, top8_weights) = parse_and_strip_top8_pairs(
            &raw_ids,
            &raw_weights,
            "D1IncomingExpertFire::from_json_value",
        )?;
        Ok(Self {
            anchor_id,
            visit_idx,
            layer,
            top8_ids,
            top8_weights,
        })
    }
}

/// Incoming `attn_spans` row with signed `anchor_id` before `id_remap` resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct D1IncomingAttnSpan {
    pub anchor_id: i64,
    pub visit_idx: VisitStepIndex,
    pub head_id: u8,
    pub span_kind: String,
    pub attn_mass: f32,
}

impl D1IncomingAttnSpan {
    pub fn from_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = val.as_object().ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "D1IncomingAttnSpan::from_json_value",
            reason: "expected JSON object for attn_span".to_string(),
        })?;
        let anchor_id = obj
            .get("anchor_id")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::anchor_id",
                reason: "missing `anchor_id`".to_string(),
            })?;
        let visit_u8 = obj
            .get("visit_idx")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::visit_idx",
                reason: "invalid u8 `visit_idx`".to_string(),
            })?;
        let visit_idx = VisitStepIndex::new(usize::from(visit_u8));
        validate_inkling_visit_and_layer(visit_idx, None, "D1IncomingAttnSpan::from_json_value")?;
        let head_id = obj
            .get("head_id")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::head_id",
                reason: "invalid u8 `head_id`".to_string(),
            })?;
        let span_kind = obj
            .get("span_kind")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::span_kind",
                reason: "missing `span_kind`".to_string(),
            })?
            .to_owned();
        let attn_mass = obj
            .get("attn_mass")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::attn_mass",
                reason: "missing float `attn_mass`".to_string(),
            })? as f32;
        if !attn_mass.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "D1IncomingAttnSpan::attn_mass",
            });
        }
        Ok(Self {
            anchor_id,
            visit_idx,
            head_id,
            span_kind,
            attn_mass,
        })
    }
}

/// Request payload for [`append_or_upsert_d1_bundle`].
#[derive(Debug, Clone)]
pub struct D1AppendBundleRequest {
    pub anchors: Vec<D1IncomingAnchor>,
    pub expert_fires: Vec<D1IncomingExpertFire>,
    pub attn_spans: Vec<D1IncomingAttnSpan>,
    pub states: Option<D1StatesTensors>,
    pub site_visits: Option<Vec<i16>>,
    pub hidden_size: usize,
    pub upsert_existing_ids: bool,
    pub extra_metadata: BTreeMap<String, String>,
}

impl Default for D1AppendBundleRequest {
    fn default() -> Self {
        Self {
            anchors: Vec::new(),
            expert_fires: Vec::new(),
            attn_spans: Vec::new(),
            states: None,
            site_visits: None,
            hidden_size: INKLING_HIDDEN_SIZE,
            upsert_existing_ids: true,
            extra_metadata: BTreeMap::new(),
        }
    }
}

impl D1AppendBundleRequest {
    /// Parse a JSON request matching `bundle_io.py append-json`.
    pub fn from_json_value(payload: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = payload
            .as_object()
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1AppendBundleRequest::from_json_value",
                reason: "expected JSON object".to_string(),
            })?;
        let raw_anchors = obj
            .get("anchors")
            .or_else(|| obj.get("rows"))
            .and_then(serde_json::Value::as_array);
        let mut anchors = Vec::new();
        if let Some(arr) = raw_anchors {
            anchors.reserve(arr.len());
            for item in arr {
                anchors.push(D1IncomingAnchor::from_json_value(item)?);
            }
        }
        let mut expert_fires = Vec::new();
        if let Some(arr) = obj.get("expert_fires").and_then(serde_json::Value::as_array) {
            expert_fires.reserve(arr.len());
            for item in arr {
                expert_fires.push(D1IncomingExpertFire::from_json_value(item)?);
            }
        }
        let mut attn_spans = Vec::new();
        if let Some(arr) = obj.get("attn_spans").and_then(serde_json::Value::as_array) {
            attn_spans.reserve(arr.len());
            for item in arr {
                attn_spans.push(D1IncomingAttnSpan::from_json_value(item)?);
            }
        }
        let site_visits = match obj.get("site_visits").and_then(serde_json::Value::as_array) {
            Some(arr) => {
                let max_visits =
                    RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
                let mut sv = Vec::with_capacity(arr.len());
                for v in arr {
                    let s = v
                        .as_i64()
                        .and_then(|x| i16::try_from(x).ok())
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: "D1AppendBundleRequest::site_visits",
                            reason: format!("invalid i16 site_visit {v}"),
                        })?;
                    if s < 0 || s >= max_visits {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "D1AppendBundleRequest::site_visits",
                            reason: format!("site_visit {s} out of 0..{max_visits} bounds"),
                        });
                    }
                    sv.push(s);
                }
                Some(sv)
            }
            None => None,
        };
        let hidden_size = obj
            .get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .map_or(INKLING_HIDDEN_SIZE, |v| (v as usize).max(1));
        let upsert_existing_ids = obj
            .get("upsert_existing_ids")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);

        Ok(Self {
            anchors,
            expert_fires,
            attn_spans,
            states: None,
            site_visits,
            hidden_size,
            upsert_existing_ids,
            extra_metadata: BTreeMap::new(),
        })
    }
}

fn write_parquet_batch_atomic(batch: &RecordBatch, dest: &Path) -> Result<(), InklingCompilerError> {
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

fn write_states_safetensors_atomic(
    states: &D1StatesTensors,
    dest: &Path,
) -> Result<(), InklingCompilerError> {
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| bundle_io_err(dest, e.to_string()))?;
    }
    let n_sites = states.site_visits.len();
    let d = states.hidden_size;
    let n_anchors = states.n_anchors;
    if d == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "write_states_safetensors_atomic",
            reason: "hidden_size must be >= 1".to_string(),
        });
    }
    let expected = n_anchors * n_sites * d;
    if states.mlp_in_bf16.len() != expected || states.resid_post_bf16.len() != expected {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "write_states_safetensors_atomic",
            expected,
            actual: states.mlp_in_bf16.len().min(states.resid_post_bf16.len()),
        });
    }

    let encode_bf16 = |vals: &[bf16], ctx: &'static str| -> Result<Vec<u8>, InklingCompilerError> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            if !v.to_f32().is_finite() {
                return Err(InklingCompilerError::NonFinite { context: ctx });
            }
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    };
    let mlp_bytes = encode_bf16(&states.mlp_in_bf16, "write_states::mlp_in")?;
    let res_bytes = encode_bf16(&states.resid_post_bf16, "write_states::resid_post")?;
    let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
    let mut sv_bytes = Vec::with_capacity(n_sites * 2);
    for &sv in &states.site_visits {
        if sv < 0 || sv >= max_visits {
            return Err(InklingCompilerError::InvalidSpec {
                context: "write_states_safetensors_atomic::site_visits",
                reason: format!("site_visits entry {sv} out of range 0..{max_visits}"),
            });
        }
        sv_bytes.extend_from_slice(&sv.to_le_bytes());
    }
    let hf_bytes_opt = match &states.h_final_bf16 {
        Some(hf) => {
            if hf.len() != n_anchors * d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "write_states::h_final",
                    expected: n_anchors * d,
                    actual: hf.len(),
                });
            }
            Some(encode_bf16(hf, "write_states::h_final")?)
        }
        None => None,
    };

    let mut meta = HashMap::new();
    for (k, v) in &states.extra_metadata {
        meta.insert(k.clone(), v.clone());
    }
    meta.insert(
        "schema_version".to_string(),
        D1_BUNDLE_SCHEMA_VERSION.to_string(),
    );
    meta.insert("n_anchors".to_string(), n_anchors.to_string());
    meta.insert("n_sites".to_string(), n_sites.to_string());
    meta.insert("hidden_size".to_string(), d.to_string());

    let tmp = sibling_tmp_path(dest);
    let ser_res = (|| -> Result<(), InklingCompilerError> {
        let mut views = vec![
            (
                "mlp_in",
                TensorView::new(Dtype::BF16, vec![n_anchors, n_sites, d], &mlp_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ),
            (
                "resid_post",
                TensorView::new(Dtype::BF16, vec![n_anchors, n_sites, d], &res_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ),
            (
                "site_visits",
                TensorView::new(Dtype::I16, vec![n_sites], &sv_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ),
        ];
        if let Some(ref hf_bytes) = hf_bytes_opt {
            views.push((
                "h_final",
                TensorView::new(Dtype::BF16, vec![n_anchors, d], hf_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ));
        }
        serialize_to_file(views, Some(meta), &tmp)
            .map_err(|e| bundle_io_err(&tmp, format!("serialize_to_file: {e}")))?;
        let written_f = OpenOptions::new()
            .write(true)
            .open(&tmp)
            .map_err(|e| bundle_io_err(&tmp, format!("reopening states tmp for fsync: {e}")))?;
        written_f
            .sync_all()
            .map_err(|e| bundle_io_err(&tmp, format!("sync_all states tmp: {e}")))
    })();
    if let Err(err) = ser_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        bundle_io_err(dest, format!("rename tmp -> dest failed: {e}"))
    })
}

fn build_anchors_record_batch(anchors: &[D1AnchorRecord]) -> Result<RecordBatch, InklingCompilerError> {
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
            ("build_anchors_record_batch::orient_entropy_nats", row.orient_entropy_nats),
            ("build_anchors_record_batch::opcode_margin_logits", row.opcode_margin_logits),
            ("build_anchors_record_batch::v41_whitened_max_lag4_cos", row.v41_whitened_max_lag4_cos),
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
    validate_zero_float_vector_columns(&schema, ParquetSafetensorsBundlePaths::ANCHORS_FILENAME, false)?;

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

fn build_expert_fires_record_batch(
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
        let v_u8 = u8::try_from(ef.visit_idx.get()).map_err(|_| InklingCompilerError::InvalidSpec {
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

fn build_attn_spans_record_batch(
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
        let v_u8 = u8::try_from(sp.visit_idx.get()).map_err(|_| InklingCompilerError::InvalidSpec {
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

fn read_str_at(col: &dyn Array, row: usize, col_name: &str, path: &Path) -> Result<Option<String>, InklingCompilerError> {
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
        format!("column {col_name:?} expected string type, got {:?}", col.data_type()),
    ))
}

fn read_i64_at(col: &dyn Array, row: usize, col_name: &str, path: &Path) -> Result<Option<i64>, InklingCompilerError> {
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
        format!("column {col_name:?} expected Int64, got {:?}", col.data_type()),
    ))
}

fn read_i32_at(col: &dyn Array, row: usize, col_name: &str, path: &Path) -> Result<Option<i32>, InklingCompilerError> {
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
        format!("column {col_name:?} expected Int32, got {:?}", col.data_type()),
    ))
}

fn read_bool_at(col: &dyn Array, row: usize, col_name: &str, path: &Path) -> Result<Option<bool>, InklingCompilerError> {
    if col.is_null(row) {
        return Ok(None);
    }
    let arr = col
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| {
            bundle_io_err(
                path,
                format!("column {col_name:?} expected Boolean, got {:?}", col.data_type()),
            )
        })?;
    Ok(Some(arr.value(row)))
}

fn read_f32_at(col: &dyn Array, row: usize, col_name: &'static str, path: &Path) -> Result<Option<f32>, InklingCompilerError> {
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
        format!("column {col_name:?} expected Float32, got {:?}", col.data_type()),
    ))
}

/// Read and validate `anchors.parquet` in pure Rust (`0` Python subprocesses), tolerating both
/// 22-column base tables and 26-column Phenomenon Vault tables written by `bundle_io.py`.
pub fn read_d1_anchors_parquet(path: &Path) -> Result<Vec<D1AnchorRecord>, InklingCompilerError> {
    let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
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
                    Some(c) => read_str_at(c.as_ref(), r, "actor_path", path)?
                        .filter(|s| !s.is_empty()),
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
            validate_inkling_visit_and_layer(visit_idx, Some(layer), "read_d1_expert_fires_parquet")?;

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

/// Load a complete 4-file `D1` bundle (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`,
/// `states.safetensors`) in pure Rust (`0` Python subprocesses), resolving `<bundle_dir>/current/`
/// first when present and validating schemas, `0` float-vector Parquet columns, `generation_manifest.json`,
/// and `0..N-1` `n_anchors` parity across all 4 files (`R-8`).
pub fn load_hydrated_d1_bundle(
    bundle_dir: &Path,
) -> Result<(Vec<D1AnchorRecord>, HydratedLabStatesBundle), InklingCompilerError> {
    let paths = resolve_d1_bundle_read_paths(bundle_dir);
    for req in [
        &paths.anchors_parquet,
        &paths.expert_fires_parquet,
        &paths.attn_spans_parquet,
        &paths.states_safetensors,
    ] {
        if !req.is_file() {
            return Err(bundle_io_err(
                req,
                format!("missing required D1 bundle file: {}", req.display()),
            ));
        }
    }

    let anchors = read_d1_anchors_parquet(&paths.anchors_parquet)?;
    let fires = read_d1_expert_fires_parquet(&paths.expert_fires_parquet)?;
    let spans = read_d1_attn_spans_parquet(&paths.attn_spans_parquet)?;

    let n_anchors = anchors.len();
    for ef in &fires {
        if (ef.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &paths.expert_fires_parquet,
                format!(
                    "expert_fires anchor_id={} >= n_anchors={n_anchors}",
                    ef.anchor_id
                ),
            ));
        }
    }
    for sp in &spans {
        if (sp.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &paths.attn_spans_parquet,
                format!(
                    "attn_spans anchor_id={} >= n_anchors={n_anchors}",
                    sp.anchor_id
                ),
            ));
        }
    }

    if let Some(gen_parent) = paths.anchors_parquet.parent() {
        let manifest_path = gen_parent.join(D1_GENERATION_MANIFEST_FILENAME);
        if manifest_path.is_file() {
            let raw_m = std::fs::read_to_string(&manifest_path)
                .map_err(|e| bundle_io_err(&manifest_path, e.to_string()))?;
            let manifest: D1GenerationManifest = serde_json::from_str(&raw_m).map_err(|e| {
                bundle_io_err(&manifest_path, format!("invalid generation_manifest.json: {e}"))
            })?;
            if manifest.n_anchors != n_anchors {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "load_hydrated_d1_bundle::generation_manifest_n_anchors",
                    expected: n_anchors,
                    actual: manifest.n_anchors,
                });
            }
        }
    }

    let states = HydratedLabStatesBundle::from_safetensors_path(&paths.states_safetensors)?;
    if states.n_anchors != n_anchors {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "load_hydrated_d1_bundle::anchor_count",
            expected: n_anchors,
            actual: states.n_anchors,
        });
    }
    Ok((anchors, states))
}

enum GenerationPayload<'a> {
    Fresh {
        ef_batch: &'a RecordBatch,
        as_batch: &'a RecordBatch,
        states: &'a D1StatesTensors,
    },
    ReuseExisting(&'a ParquetSafetensorsBundlePaths),
}

fn publish_d1_generation_unlocked(
    root_dir: &Path,
    n_anchors: usize,
    anchors_batch: &RecordBatch,
    payload: GenerationPayload<'_>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let gen_uuid = generate_generation_uuid_hex();
    let gens_root = root_dir.join(D1_GENERATIONS_DIRNAME);
    let gen_dir_name = format!("gen_{gen_uuid}");
    let gen_dir = gens_root.join(&gen_dir_name);
    std::fs::create_dir_all(&gen_dir).map_err(|e| bundle_io_err(&gen_dir, e.to_string()))?;

    let gen_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&gen_dir);
    write_parquet_batch_atomic(anchors_batch, &gen_paths.anchors_parquet)?;

    match payload {
        GenerationPayload::Fresh {
            ef_batch,
            as_batch,
            states,
        } => {
            write_parquet_batch_atomic(ef_batch, &gen_paths.expert_fires_parquet)?;
            write_parquet_batch_atomic(as_batch, &gen_paths.attn_spans_parquet)?;
            write_states_safetensors_atomic(states, &gen_paths.states_safetensors)?;
        }
        GenerationPayload::ReuseExisting(reuse) => {
            hardlink_or_copy_atomic(&reuse.expert_fires_parquet, &gen_paths.expert_fires_parquet)?;
            hardlink_or_copy_atomic(&reuse.attn_spans_parquet, &gen_paths.attn_spans_parquet)?;
            hardlink_or_copy_atomic(&reuse.states_safetensors, &gen_paths.states_safetensors)?;
        }
    }

    let mut files = BTreeMap::new();
    files.insert(
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.anchors_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.expert_fires_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.attn_spans_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::STATES_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.states_safetensors)?,
    );

    let manifest = D1GenerationManifest {
        schema_version: D1_BUNDLE_SCHEMA_VERSION.to_string(),
        generation_uuid: gen_uuid.clone(),
        n_anchors,
        files,
    };
    let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
    let manifest_tmp = sibling_tmp_path(&manifest_path);
    {
        let mut mf = File::create(&manifest_tmp)
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        let raw_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.write_all(format!("{raw_json}\n").as_bytes())
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.sync_all()
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
    }
    std::fs::rename(&manifest_tmp, &manifest_path)
        .map_err(|e| bundle_io_err(&manifest_path, e.to_string()))?;
    fsync_dir_best_effort(&gen_dir);
    fsync_dir_best_effort(&gens_root);

    let current_link = root_dir.join(D1_CURRENT_SYMLINK_NAME);
    let tmp_link = root_dir.join(format!(
        ".{D1_CURRENT_SYMLINK_NAME}.tmp.{}.{}",
        std::process::id(),
        &gen_uuid[..8]
    ));
    let _ = std::fs::remove_file(&tmp_link);
    #[cfg(unix)]
    {
        let rel_target = Path::new(D1_GENERATIONS_DIRNAME).join(&gen_dir_name);
        std::os::unix::fs::symlink(&rel_target, &tmp_link)
            .map_err(|e| bundle_io_err(&tmp_link, format!("creating current symlink: {e}")))?;
    }
    std::fs::rename(&tmp_link, &current_link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_link);
        bundle_io_err(&current_link, format!("swapping current symlink: {e}"))
    })?;
    fsync_dir_best_effort(root_dir);

    let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(root_dir);
    hardlink_or_copy_atomic(&gen_paths.anchors_parquet, &top_paths.anchors_parquet)?;
    hardlink_or_copy_atomic(
        &gen_paths.expert_fires_parquet,
        &top_paths.expert_fires_parquet,
    )?;
    hardlink_or_copy_atomic(&gen_paths.attn_spans_parquet, &top_paths.attn_spans_parquet)?;
    hardlink_or_copy_atomic(&gen_paths.states_safetensors, &top_paths.states_safetensors)?;
    fsync_dir_best_effort(root_dir);

    Ok(top_paths)
}

fn write_d1_bundle_unlocked(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    if states.n_anchors != anchors.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "write_d1_bundle::n_anchors",
            expected: anchors.len(),
            actual: states.n_anchors,
        });
    }
    let anchors_batch = build_anchors_record_batch(anchors)?;
    let ef_batch = build_expert_fires_record_batch(expert_fires, anchors.len())?;
    let as_batch = build_attn_spans_record_batch(attn_spans, anchors.len())?;

    publish_d1_generation_unlocked(
        bundle_dir,
        anchors.len(),
        &anchors_batch,
        GenerationPayload::Fresh {
            ef_batch: &ef_batch,
            as_batch: &as_batch,
            states,
        },
    )
}

/// Atomically write all 4 `D1` bundle files (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) + `generation_manifest.json` inside
/// `<bundle_dir>/generations/gen_<uuid>/`, `fsync`, swap `<bundle_dir>/current`, and refresh
/// top-level hardlinks under `.d1.lock` (`R-8`).
pub fn write_d1_bundle(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    write_d1_bundle_unlocked(bundle_dir, anchors, states, expert_fires, attn_spans)
}

/// Atomically append or upsert rows into a canonical 4-file `D1` bundle (`1:1` parity with
/// `bundle_io.append_to_unified_bundle`: natural-key `(run_id, actor_id, turn_seq, anchor_kind, trajectory_role)`
/// upsert, `k_div` non-clobbering append, banning `bf16::ZERO` state fabrication on appended rows,
/// and generational publication under `.d1.lock`).
pub fn append_or_upsert_d1_bundle(
    bundle_dir: &Path,
    req: &D1AppendBundleRequest,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
    let read_paths = resolve_d1_bundle_read_paths(bundle_dir);

    let existing_anchors = if read_paths.anchors_parquet.is_file()
        && std::fs::metadata(&read_paths.anchors_parquet).is_ok_and(|m| m.len() > 0)
    {
        read_d1_anchors_parquet(&read_paths.anchors_parquet)?
    } else {
        Vec::new()
    };
    let existing_ef = if read_paths.expert_fires_parquet.is_file()
        && std::fs::metadata(&read_paths.expert_fires_parquet).is_ok_and(|m| m.len() > 0)
    {
        read_d1_expert_fires_parquet(&read_paths.expert_fires_parquet)?
    } else {
        Vec::new()
    };
    let existing_as = if read_paths.attn_spans_parquet.is_file()
        && std::fs::metadata(&read_paths.attn_spans_parquet).is_ok_and(|m| m.len() > 0)
    {
        read_d1_attn_spans_parquet(&read_paths.attn_spans_parquet)?
    } else {
        Vec::new()
    };

    // Prefer pre-streamed top-level `states.safetensors` when `GymTraceDeck` / worker grew it ahead
    // of `current/` prior to Parquet flush; otherwise read from `read_paths.states_safetensors`.
    let mut existing_states = if read_paths.states_safetensors.is_file()
        && std::fs::metadata(&read_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
    {
        Some(D1StatesTensors::read_from_safetensors_path(
            &read_paths.states_safetensors,
        )?)
    } else {
        None
    };
    if req.states.is_none()
        && top_paths.states_safetensors != read_paths.states_safetensors
        && top_paths.states_safetensors.is_file()
        && std::fs::metadata(&top_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
    {
        if let Ok(top_st) = D1StatesTensors::read_from_safetensors_path(&top_paths.states_safetensors) {
            if existing_states
                .as_ref()
                .is_none_or(|cur_st| top_st.n_anchors > cur_st.n_anchors)
            {
                existing_states = Some(top_st);
            }
        }
    }

    let n_existing = existing_anchors.len();
    let (site_visits, eff_d, mut merged_meta, base_mlp, base_res, base_hf) = match existing_states {
        Some(st) => {
            let sv = st.site_visits;
            let d = st.hidden_size;
            (
                sv,
                d,
                st.extra_metadata,
                st.mlp_in_bf16,
                st.resid_post_bf16,
                st.h_final_bf16,
            )
        }
        None => {
            if n_existing > 0 {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "append_or_upsert_d1_bundle::missing_existing_states",
                    reason: format!(
                        "existing bundle has {n_existing} anchor rows without states.safetensors; zero-padding BF16 states is forbidden"
                    ),
                });
            }
            let sv = req
                .states
                .as_ref()
                .map(|s| s.site_visits.clone())
                .or_else(|| req.site_visits.clone())
                .unwrap_or_else(|| vec![41_i16]);
            let d = req
                .states
                .as_ref()
                .map_or_else(|| req.hidden_size.max(1), |s| s.hidden_size.max(1));
            (sv, d, BTreeMap::new(), Vec::new(), Vec::new(), None)
        }
    };

    let n_sites = site_visits.len();
    let mut merged_rows = existing_anchors;
    #[allow(clippy::type_complexity)]
    let mut natural_keys: HashMap<(String, String, u32, D1AnchorKind, TrajectoryRole), usize> =
        merged_rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                !matches!(r.anchor_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
            })
            .map(|(idx, r)| {
                (
                    (
                        r.run_id.clone(),
                        r.actor_id.clone(),
                        r.turn_seq,
                        r.anchor_kind,
                        r.trajectory_role,
                    ),
                    idx,
                )
            })
            .collect();

    let mut appended_rows: Vec<D1AnchorRecord> = Vec::new();
    let mut id_remap: HashMap<i64, usize> = HashMap::new();

    for item in &req.anchors {
        let in_run_id = item
            .run_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let in_actor = item
            .actor_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("root");
        let raw_in_turn = item.turn_seq.unwrap_or(0);
        let in_turn =
            u32::try_from(raw_in_turn).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "append_or_upsert_d1_bundle::turn_seq",
                reason: format!("negative turn_seq={raw_in_turn}"),
            })?;
        let in_kind =
            normalize_d1_anchor_kind(item.anchor_kind.as_deref().unwrap_or("cot_end_handoff"))?;
        let in_role = match item.trajectory_role.as_deref().filter(|s| !s.trim().is_empty()) {
            Some(raw_role) => raw_role.parse::<TrajectoryRole>().map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "append_or_upsert_d1_bundle::trajectory_role",
                    reason: e.to_string(),
                }
            })?,
            None => TrajectoryRole::PrimaryEpisode,
        };
        let nat_key = (
            in_run_id.to_owned(),
            in_actor.to_owned(),
            in_turn,
            in_kind,
            in_role,
        );

        let mut upsert_target_idx: Option<usize> = None;
        if req.upsert_existing_ids
            && req
                .states
                .as_ref()
                .is_none_or(|s| s.n_anchors < req.anchors.len())
            && !matches!(in_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
        {
            if let Some(req_aid) = item.requested_anchor_id {
                if let Ok(req_u) = usize::try_from(req_aid) {
                    if req_u < n_existing
                        && merged_rows[req_u].run_id == in_run_id
                        && merged_rows[req_u].trajectory_role == in_role
                    {
                        upsert_target_idx = Some(req_u);
                    }
                }
            }
            if upsert_target_idx.is_none() {
                upsert_target_idx = natural_keys.get(&nat_key).copied();
            }
        }

        if let Some(target_idx) = upsert_target_idx {
            let mut remapped_item = item.clone();
            if let Some(raw_pid) = remapped_item.parent_anchor_id {
                if let Some(&mapped_pid) = id_remap.get(&raw_pid) {
                    remapped_item.parent_anchor_id = Some(mapped_pid as i64);
                }
            }
            if target_idx < merged_rows.len() {
                remapped_item.apply_upsert_onto(&mut merged_rows[target_idx])?;
                merged_rows[target_idx].anchor_id = AnchorId::new(target_idx as u64);
            } else {
                let app_idx = target_idx - merged_rows.len();
                remapped_item.apply_upsert_onto(&mut appended_rows[app_idx])?;
                appended_rows[app_idx].anchor_id = AnchorId::new(target_idx as u64);
            }
            if let Some(req_aid) = item.requested_anchor_id {
                id_remap.insert(req_aid, target_idx);
            }
        } else {
            let assigned_id = merged_rows.len() + appended_rows.len();
            if let Some(req_aid) = item.requested_anchor_id {
                id_remap.insert(req_aid, assigned_id);
            }
            let built = item.clone().into_record_with_id(assigned_id, &id_remap)?;
            if !matches!(
                built.anchor_kind,
                D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor
            ) {
                natural_keys.insert(nat_key, assigned_id);
            }
            appended_rows.push(built);
        }
    }

    let n_appended = appended_rows.len();
    merged_rows.extend(appended_rows);
    let total_anchors = merged_rows.len();

    if n_sites == 0
        && merged_rows.iter().any(|r| {
            matches!(r.anchor_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
                || !r.trajectory_role.is_primary_episode()
        })
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "append_or_upsert_d1_bundle::zero_site_counterfactual",
            reason: "k_div and counterfactual rows require n_sites >= 1 captured hidden states"
                .to_string(),
        });
    }

    let row_stride = n_sites * eff_d;
    let existing_elems = n_existing * row_stride;
    let target_elems = total_anchors * row_stride;
    let (mut total_mlp, mut total_res, mut total_hf) = (base_mlp, base_res, base_hf);
    if let Some(ref incoming_states) = req.states {
        if total_mlp.len() != existing_elems || total_res.len() != existing_elems {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "append_or_upsert_d1_bundle::existing_states_vs_anchors",
                expected: existing_elems,
                actual: total_mlp.len().min(total_res.len()),
            });
        }
        if incoming_states.n_anchors != n_appended {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "append_or_upsert_d1_bundle::states_batch",
                expected: n_appended,
                actual: incoming_states.n_anchors,
            });
        }
        if incoming_states.site_visits != site_visits || incoming_states.hidden_size != eff_d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "append_or_upsert_d1_bundle::states_shape",
                expected: row_stride,
                actual: incoming_states.site_visits.len() * incoming_states.hidden_size,
            });
        }
        total_mlp.extend_from_slice(&incoming_states.mlp_in_bf16);
        total_res.extend_from_slice(&incoming_states.resid_post_bf16);
        match (&mut total_hf, &incoming_states.h_final_bf16) {
            (Some(existing_hf), Some(new_hf)) => existing_hf.extend_from_slice(new_hf),
            (Some(existing_hf), None) => {
                existing_hf.resize(total_anchors * eff_d, bf16::ZERO);
            }
            (None, Some(new_hf)) if n_existing == 0 => {
                total_hf = Some(new_hf.clone());
            }
            _ => {}
        }
        for (k, v) in &incoming_states.extra_metadata {
            merged_meta.insert(k.clone(), v.clone());
        }
    } else if total_mlp.len() == target_elems && total_res.len() == target_elems {
        // `states.safetensors` already holds all `total_anchors` rows (either an in-place
        // metadata upsert onto existing `anchor_id`s with `n_appended == 0` or row-for-row
        // pre-streamed `GymTraceDeck` states written turn-by-turn before `anchors.parquet` flush).
        if let Some(ref mut hf) = total_hf {
            let target_hf_elems = total_anchors * eff_d;
            if hf.len() < target_hf_elems {
                hf.resize(target_hf_elems, bf16::ZERO);
            } else if hf.len() > target_hf_elems {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "append_or_upsert_d1_bundle::prepopulated_h_final",
                    expected: target_hf_elems,
                    actual: hf.len(),
                });
            }
        }
    } else if n_appended > 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "append_or_upsert_d1_bundle::missing_states",
            reason: format!(
                "cannot append {n_appended} new anchor rows with states=None (zero-padding BF16 states is forbidden; only metadata upserts onto existing anchor_ids or pre-streamed states may omit states)"
            ),
        });
    } else {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "append_or_upsert_d1_bundle::states_alignment",
            expected: target_elems,
            actual: total_mlp.len(),
        });
    }

    for (k, v) in &req.extra_metadata {
        merged_meta.insert(k.clone(), v.clone());
    }

    let mut total_ef = existing_ef;
    for ef in &req.expert_fires {
        let mapped_aid = if let Some(&m) = id_remap.get(&ef.anchor_id) {
            AnchorId::new(m as u64)
        } else {
            AnchorId::try_from(ef.anchor_id).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "append_or_upsert_d1_bundle::expert_fires",
                reason: format!("negative unmapped expert_fires anchor_id={}", ef.anchor_id),
            })?
        };
        if let Some(existing_slot) = total_ef.iter_mut().find(|prev| {
            prev.anchor_id == mapped_aid && prev.visit_idx == ef.visit_idx && prev.layer == ef.layer
        }) {
            existing_slot.top8_ids.clone_from(&ef.top8_ids);
            existing_slot.top8_weights.clone_from(&ef.top8_weights);
        } else {
            total_ef.push(D1ExpertFireRecord {
                anchor_id: mapped_aid,
                visit_idx: ef.visit_idx,
                layer: ef.layer,
                top8_ids: ef.top8_ids.clone(),
                top8_weights: ef.top8_weights.clone(),
            });
        }
    }

    let mut total_as = existing_as;
    for sp in &req.attn_spans {
        let mapped_aid = if let Some(&m) = id_remap.get(&sp.anchor_id) {
            AnchorId::new(m as u64)
        } else {
            AnchorId::try_from(sp.anchor_id).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "append_or_upsert_d1_bundle::attn_spans",
                reason: format!("negative unmapped attn_spans anchor_id={}", sp.anchor_id),
            })?
        };
        if let Some(existing_span) = total_as.iter_mut().find(|prev| {
            prev.anchor_id == mapped_aid
                && prev.visit_idx == sp.visit_idx
                && prev.head_id == sp.head_id
                && prev.span_kind == sp.span_kind
        }) {
            existing_span.attn_mass = sp.attn_mass;
        } else {
            total_as.push(D1AttnSpanRecord {
                anchor_id: mapped_aid,
                visit_idx: sp.visit_idx,
                head_id: sp.head_id,
                span_kind: sp.span_kind.clone(),
                attn_mass: sp.attn_mass,
            });
        }
    }

    let final_states = D1StatesTensors {
        site_visits,
        n_anchors: total_anchors,
        hidden_size: eff_d,
        mlp_in_bf16: total_mlp,
        resid_post_bf16: total_res,
        h_final_bf16: total_hf,
        extra_metadata: merged_meta,
    };

    write_d1_bundle_unlocked(
        &top_paths.bundle_dir,
        &merged_rows,
        &final_states,
        &total_ef,
        &total_as,
    )
}

/// Truncate trailing orphaned pre-streamed anchor rows in `states.safetensors` down to
/// `max_anchors` (used when an episode times out mid-tool-execution after `generate_span` already
/// appended a trailing state row before the turn completed).
pub fn truncate_d1_states_safetensors_to_anchors(
    states_path: &Path,
    max_anchors: usize,
) -> Result<bool, InklingCompilerError> {
    if !states_path.is_file()
        || std::fs::metadata(states_path).is_ok_and(|m| m.len() == 0)
    {
        return Ok(false);
    }
    let mut states = D1StatesTensors::read_from_safetensors_path(states_path)?;
    if states.n_anchors <= max_anchors {
        return Ok(false);
    }
    states.truncate_anchors(max_anchors);
    write_states_safetensors_atomic(&states, states_path)?;
    Ok(true)
}

/// Atomically merge an isolated per-episode staged 4-file `D1` bundle (`staging_dir`) into a
/// shared `root_bundle_dir`, rebasing every staged `anchor_id` and `parent_anchor_id` contiguously
/// onto `root_bundle_dir`'s next `AnchorId` across `anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, and `states.safetensors` (`1:1` row alignment) and returning the
/// `local_anchor_id -> root_anchor_id` map.
pub fn merge_episode_d1_bundle_into_root(
    staging_dir: &Path,
    root_bundle_dir: &Path,
) -> Result<(ParquetSafetensorsBundlePaths, BTreeMap<i64, AnchorId>), InklingCompilerError> {
    let staging_paths = resolve_d1_bundle_read_paths(staging_dir);
    for req in [
        &staging_paths.anchors_parquet,
        &staging_paths.expert_fires_parquet,
        &staging_paths.attn_spans_parquet,
        &staging_paths.states_safetensors,
    ] {
        if !req.is_file() {
            return Err(bundle_io_err(
                req,
                format!("missing staged D1 bundle file: {}", req.display()),
            ));
        }
    }

    let staged_anchors = read_d1_anchors_parquet(&staging_paths.anchors_parquet)?;
    let staged_ef = read_d1_expert_fires_parquet(&staging_paths.expert_fires_parquet)?;
    let staged_as = read_d1_attn_spans_parquet(&staging_paths.attn_spans_parquet)?;
    let staged_states =
        D1StatesTensors::read_from_safetensors_path(&staging_paths.states_safetensors)?;

    let n_staged = staged_anchors.len();
    if staged_states.n_anchors != n_staged {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::staged_states_vs_anchors",
            expected: n_staged,
            actual: staged_states.n_anchors,
        });
    }
    for ef in &staged_ef {
        if (ef.anchor_id.get() as usize) >= n_staged {
            return Err(bundle_io_err(
                &staging_paths.expert_fires_parquet,
                format!(
                    "staged expert_fires anchor_id={} >= n_staged={n_staged}",
                    ef.anchor_id
                ),
            ));
        }
    }
    for sp in &staged_as {
        if (sp.anchor_id.get() as usize) >= n_staged {
            return Err(bundle_io_err(
                &staging_paths.attn_spans_parquet,
                format!(
                    "staged attn_spans anchor_id={} >= n_staged={n_staged}",
                    sp.anchor_id
                ),
            ));
        }
    }

    let _guard = acquire_d1_bundle_lock(root_bundle_dir)?;
    let root_top = ParquetSafetensorsBundlePaths::from_bundle_dir(root_bundle_dir);
    let root_read = resolve_d1_bundle_read_paths(root_bundle_dir);

    let has_root_anchors = root_read.anchors_parquet.is_file()
        && std::fs::metadata(&root_read.anchors_parquet).is_ok_and(|m| m.len() > 0);
    let has_root_states = root_read.states_safetensors.is_file()
        && std::fs::metadata(&root_read.states_safetensors).is_ok_and(|m| m.len() > 0);

    if !has_root_anchors && !has_root_states {
        let mut id_remap = BTreeMap::new();
        for idx in 0..n_staged {
            id_remap.insert(idx as i64, AnchorId::new(idx as u64));
        }
        let written = write_d1_bundle_unlocked(
            &root_top.bundle_dir,
            &staged_anchors,
            &staged_states,
            &staged_ef,
            &staged_as,
        )?;
        return Ok((written, id_remap));
    }

    if has_root_anchors != has_root_states {
        return Err(bundle_io_err(
            &root_top.bundle_dir,
            format!(
                "incomplete root D1 bundle at {}: anchors_exists={has_root_anchors}, states_exists={has_root_states}",
                root_top.bundle_dir.display()
            ),
        ));
    }

    let mut merged_anchors = read_d1_anchors_parquet(&root_read.anchors_parquet)?;
    let mut merged_ef = if root_read.expert_fires_parquet.is_file()
        && std::fs::metadata(&root_read.expert_fires_parquet).is_ok_and(|m| m.len() > 0)
    {
        read_d1_expert_fires_parquet(&root_read.expert_fires_parquet)?
    } else {
        Vec::new()
    };
    let mut merged_as = if root_read.attn_spans_parquet.is_file()
        && std::fs::metadata(&root_read.attn_spans_parquet).is_ok_and(|m| m.len() > 0)
    {
        read_d1_attn_spans_parquet(&root_read.attn_spans_parquet)?
    } else {
        Vec::new()
    };
    let existing_states =
        D1StatesTensors::read_from_safetensors_path(&root_read.states_safetensors)?;

    let n_existing = merged_anchors.len();
    if existing_states.n_anchors != n_existing {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::existing_states_vs_anchors",
            expected: n_existing,
            actual: existing_states.n_anchors,
        });
    }

    if n_staged == 0 {
        return Ok((root_top, BTreeMap::new()));
    }

    if n_existing == 0 {
        let mut id_remap = BTreeMap::new();
        for idx in 0..n_staged {
            id_remap.insert(idx as i64, AnchorId::new(idx as u64));
        }
        let mut adopted_states = staged_states;
        for (k, v) in existing_states.extra_metadata {
            adopted_states.extra_metadata.entry(k).or_insert(v);
        }
        let written = write_d1_bundle_unlocked(
            &root_top.bundle_dir,
            &staged_anchors,
            &adopted_states,
            &staged_ef,
            &staged_as,
        )?;
        return Ok((written, id_remap));
    }

    let row_stride = existing_states.site_visits.len() * existing_states.hidden_size;
    if staged_states.site_visits != existing_states.site_visits
        || staged_states.hidden_size != existing_states.hidden_size
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::states_shape",
            expected: row_stride,
            actual: staged_states.site_visits.len() * staged_states.hidden_size,
        });
    }

    let base_offset = n_existing as u64;
    let total_anchors = n_existing + n_staged;
    let d = existing_states.hidden_size;
    let mut id_remap = BTreeMap::new();

    merged_anchors.reserve(n_staged);
    for (local_idx, mut rec) in staged_anchors.into_iter().enumerate() {
        let assigned = AnchorId::new(base_offset + (local_idx as u64));
        id_remap.insert(local_idx as i64, assigned);
        rec.anchor_id = assigned;
        rec.parent_anchor_id = match rec.parent_anchor_id {
            AnchorParent::Root => AnchorParent::Root,
            AnchorParent::ChildOf(old_parent) => {
                AnchorParent::ChildOf(AnchorId::new(base_offset + old_parent.get()))
            }
        };
        merged_anchors.push(rec);
    }

    merged_ef.reserve(staged_ef.len());
    for mut ef in staged_ef {
        ef.anchor_id = AnchorId::new(base_offset + ef.anchor_id.get());
        merged_ef.push(ef);
    }

    merged_as.reserve(staged_as.len());
    for mut sp in staged_as {
        sp.anchor_id = AnchorId::new(base_offset + sp.anchor_id.get());
        merged_as.push(sp);
    }

    let mut total_mlp = existing_states.mlp_in_bf16;
    total_mlp.extend_from_slice(&staged_states.mlp_in_bf16);
    let mut total_res = existing_states.resid_post_bf16;
    total_res.extend_from_slice(&staged_states.resid_post_bf16);

    let total_hf = match (existing_states.h_final_bf16, staged_states.h_final_bf16) {
        (Some(mut ex_hf), Some(st_hf)) => {
            ex_hf.extend_from_slice(&st_hf);
            Some(ex_hf)
        }
        (Some(mut ex_hf), None) => {
            ex_hf.resize(total_anchors * d, bf16::ZERO);
            Some(ex_hf)
        }
        (None, Some(st_hf)) => {
            let mut padded = vec![bf16::ZERO; n_existing * d];
            padded.extend_from_slice(&st_hf);
            Some(padded)
        }
        (None, None) => None,
    };

    let mut merged_meta = existing_states.extra_metadata;
    for (k, v) in staged_states.extra_metadata {
        merged_meta.insert(k, v);
    }

    let final_states = D1StatesTensors {
        site_visits: existing_states.site_visits,
        n_anchors: total_anchors,
        hidden_size: d,
        mlp_in_bf16: total_mlp,
        resid_post_bf16: total_res,
        h_final_bf16: total_hf,
        extra_metadata: merged_meta,
    };

    let written = write_d1_bundle_unlocked(
        &root_top.bundle_dir,
        &merged_anchors,
        &final_states,
        &merged_ef,
        &merged_as,
    )?;
    Ok((written, id_remap))
}

/// Atomically backfill `h0_pass` strictly onto `TrajectoryRole::PrimaryEpisode` rows in
/// `<bundle_dir>` under `.d1.lock` (`M-3`, `R-8`, `0` Python spawns).
pub fn backfill_d1_h0_pass_parquet(
    bundle_dir: &Path,
    task_id: Option<&str>,
    run_id: Option<&str>,
    h0_pass: bool,
) -> Result<usize, InklingCompilerError> {
    if !bundle_dir.exists() {
        return Ok(0);
    }
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    let read_paths = resolve_d1_bundle_read_paths(bundle_dir);
    if !read_paths.anchors_parquet.is_file() {
        return Ok(0);
    }
    let eff_task = task_id.filter(|s| !s.is_empty());
    let eff_run = run_id.filter(|s| !s.is_empty());

    let mut rows = read_d1_anchors_parquet(&read_paths.anchors_parquet)?;
    let mut updated = 0usize;
    for row in &mut rows {
        if !row.trajectory_role.is_primary_episode() {
            continue;
        }
        let match_task = eff_task.is_none_or(|t| row.task_id == t);
        let match_run = eff_run.is_none_or(|r| row.run_id == r);
        if match_task && match_run {
            row.set_h0_pass(Some(h0_pass));
            updated += 1;
        }
    }
    if updated > 0 {
        let batch = build_anchors_record_batch(&rows)?;
        if read_paths.expert_fires_parquet.is_file()
            && read_paths.attn_spans_parquet.is_file()
            && read_paths.states_safetensors.is_file()
        {
            let _ = publish_d1_generation_unlocked(
                bundle_dir,
                rows.len(),
                &batch,
                GenerationPayload::ReuseExisting(&read_paths),
            )?;
        } else {
            let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
            write_parquet_batch_atomic(&batch, &top_paths.anchors_parquet)?;
        }
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::exo::{ExoAnchorKind, RouteScoreDomain};

    #[test]
    fn d1_bundle_write_upsert_k_div_remap_backfill_and_zero_float_vec_guard() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let bdir = tmp.path().join("bundle");
        let d = 16usize;

        // 1. [witness M-3] Appending new turns without `states` fails closed (`0` BF16 zero-padding):
        let mut init_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 0,
                    "run_id": "ep-1",
                    "task_id": "repo__task-1",
                    "repo_slug": "org/repo",
                    "trajectory_role": "primary",
                    "arm": "stock",
                    "habitat": "swe",
                    "actor_id": "root",
                    "role_stance": "coordinator",
                    "turn_seq": 0,
                    "anchor_kind": "turn_open_think",
                    "tok_idx": 4,
                    "channel": "rg",
                    "bounced": false,
                    "kv_tokens": 64,
                    "route_score_domain": "post_sigmoid_128"
                },
                {
                    "anchor_id": 1,
                    "run_id": "ep-1",
                    "task_id": "repo__task-1",
                    "repo_slug": "org/repo",
                    "trajectory_role": "primary",
                    "arm": "patch",
                    "habitat": "swe",
                    "actor_id": "root",
                    "role_stance": "implementer",
                    "turn_seq": 1,
                    "anchor_kind": "post_probe_turn",
                    "tok_idx": 18,
                    "channel": "edit",
                    "mutated": true,
                    "bounced": false,
                    "kv_tokens": 128,
                    "v41_whitened_max_lag4_cos": 0.42,
                    "route_score_domain": "exo_isa_13"
                }
            ],
            "expert_fires": [
                {
                    "anchor_id": 1,
                    "visit_idx": 47,
                    "layer": 23,
                    "top8_ids": [4, 39],
                    "top8_weights": [5.0, 3.0]
                }
            ],
            "attn_spans": [
                {
                    "anchor_id": 1,
                    "visit_idx": 47,
                    "head_id": 0,
                    "span_kind": "goal_clause_0",
                    "attn_mass": 0.625
                }
            ],
            "site_visits": [41, 47],
            "hidden_size": d,
            "upsert_existing_ids": true
        }))
        .expect("parse init_req");
        assert!(
            append_or_upsert_d1_bundle(&bdir, &init_req).is_err(),
            "appending new anchors without states must fail closed"
        );

        let init_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| (i as f32) * 0.1 + 1.0).collect();
        let init_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -((i as f32) * 0.1 + 1.0)).collect();
        init_req.states = Some(
            D1StatesTensors::from_f32_slices(vec![41, 47], 2, d, &init_mlp, &init_res, None)
                .expect("init states"),
        );

        let paths = append_or_upsert_d1_bundle(&bdir, &init_req).expect("initial write");
        assert!(paths.anchors_parquet.is_file());
        assert!(paths.states_safetensors.is_file());

        // [R-8] Verify generational seal (`current` symlink + `generation_manifest.json` + hardlink parity):
        let cur_link = bdir.join("current");
        assert!(
            std::fs::symlink_metadata(&cur_link)
                .expect("current symlink")
                .file_type()
                .is_symlink()
        );
        let resolved = resolve_d1_bundle_read_paths(&bdir);
        assert!(resolved.anchors_parquet.starts_with(&cur_link));
        let manifest_raw =
            std::fs::read_to_string(cur_link.join(D1_GENERATION_MANIFEST_FILENAME)).expect("manifest");
        let manifest: D1GenerationManifest = serde_json::from_str(&manifest_raw).expect("parse manifest");
        assert_eq!(manifest.n_anchors, 2);
        assert_eq!(manifest.files.len(), 4);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            assert_eq!(
                std::fs::metadata(&paths.anchors_parquet).unwrap().ino(),
                std::fs::metadata(&resolved.anchors_parquet).unwrap().ino()
            );
        }

        // 2. [control M-3] Pure metadata upsert onto existing turn 1 with `states: None` succeeds,
        //    whereas appending new `k_div_pre_cursor` / `k_div` rows with `states: None` fails closed:
        let pure_upsert_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 1,
                    "run_id": "ep-1",
                    "task_id": "repo__task-1",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "post_probe_digest",
                    "phenomenon_tag": "mech:copy_head"
                }
            ],
            "upsert_existing_ids": true
        }))
        .expect("pure_upsert_req");
        append_or_upsert_d1_bundle(&bdir, &pure_upsert_req).expect("pure metadata upsert");

        let mut vault_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 1,
                    "run_id": "ep-1",
                    "task_id": "repo__task-1",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "post_probe_digest",
                    "phenomenon_tag": "mech:copy_head_v2"
                },
                {
                    "parent_anchor_id": 1,
                    "run_id": "ep-1",
                    "task_id": "repo__task-1",
                    "repo_slug": "org/repo",
                    "trajectory_role": "cf_sibling:0",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "k_div",
                    "channel": "edit",
                    "h0_pass": true,
                    "emitted_token_id": 101
                },
                {
                    "parent_anchor_id": 1,
                    "run_id": "ep-1",
                    "task_id": "repo__task-1",
                    "repo_slug": "org/repo",
                    "trajectory_role": "cf_baseline",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "k_div",
                    "channel": "bash",
                    "h0_pass": false,
                    "emitted_token_id": 202
                }
            ],
            "upsert_existing_ids": true
        }))
        .expect("parse vault_req");
        assert!(
            append_or_upsert_d1_bundle(&bdir, &vault_req).is_err(),
            "appending k_div siblings without states must fail closed"
        );

        let vault_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| (i as f32) * 0.2 + 5.0).collect();
        let vault_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -((i as f32) * 0.2 + 5.0)).collect();
        vault_req.states = Some(
            D1StatesTensors::from_f32_slices(vec![41, 47], 2, d, &vault_mlp, &vault_res, None)
                .expect("vault states"),
        );
        append_or_upsert_d1_bundle(&bdir, &vault_req).expect("upsert + k_div append with states");

        let (loaded, states) = load_hydrated_d1_bundle(&bdir).expect("load_hydrated_d1_bundle");
        assert_eq!(loaded.len(), 4);
        assert_eq!(states.n_anchors, 4);
        assert_eq!(states.site_visits, vec![41, 47]);
        assert_eq!(states.hidden_size, d);
        assert_eq!(loaded[0].arm, D1ExperimentArm::Stock);
        assert_eq!(
            loaded[0].repo_slug,
            Some(RepoSlug::try_new("org/repo").unwrap())
        );
        assert_eq!(loaded[0].trajectory_role, TrajectoryRole::PrimaryEpisode);
        assert_eq!(
            loaded[0].route_score_domain,
            Some(RouteScoreDomain::PostSigmoid128)
        );
        assert_eq!(
            loaded[1].anchor_kind,
            D1AnchorKind::Hinge(ExoAnchorKind::PostProbeDigest)
        );
        assert_eq!(
            loaded[1].route_score_domain,
            Some(RouteScoreDomain::Exo13)
        );
        // `edit` turn (`exit_code: None, mutated: Some(true)`) preserves `NotSubprocess` without fabricating `0`!
        assert_eq!(loaded[1].process_exit, ProcessExitState::NotSubprocess);
        assert_eq!(loaded[1].exit_code(), None);
        assert_eq!(loaded[1].tree_mutation, WorkspaceMutationState::Mutated);
        assert_eq!(loaded[1].mutated(), Some(true));
        assert_eq!(loaded[1].episode_verdict, EpisodeH0Verdict::Pending);
        assert_eq!(loaded[1].effective_h0_pass(), None);
        assert_eq!(loaded[1].phenomenon_tag.as_deref(), Some("mech:copy_head_v2"));
        assert_eq!(loaded[2].anchor_kind, D1AnchorKind::KDiv);
        assert_eq!(
            loaded[2].trajectory_role,
            TrajectoryRole::CounterfactualSibling { sibling_idx: 0 }
        );
        assert_eq!(
            loaded[2].parent_anchor_id,
            AnchorParent::ChildOf(AnchorId::new(1))
        );
        assert_eq!(loaded[3].anchor_kind, D1AnchorKind::KDiv);
        assert_eq!(
            loaded[3].trajectory_role,
            TrajectoryRole::CounterfactualBaseline
        );
        assert_eq!(
            loaded[3].parent_anchor_id,
            AnchorParent::ChildOf(AnchorId::new(1))
        );

        let ef = read_d1_expert_fires_parquet(&paths.expert_fires_parquet).expect("read ef");
        assert_eq!(ef.len(), 1);
        assert_eq!(
            ef[0].top8_ids,
            vec![
                ExpertIndex::try_from(4).expect("e4"),
                ExpertIndex::try_from(39).expect("e39")
            ]
        );
        assert_eq!(ef[0].top8_weights, vec![5.0, 3.0]);

        // Verify raw Parquet FixedSizeList(8) right-padding with 255 on disk:
        let raw_ef_file = File::open(&paths.expert_fires_parquet).expect("open raw ef");
        let mut raw_ef_reader = ParquetRecordBatchReaderBuilder::try_new(raw_ef_file)
            .expect("reader builder")
            .build()
            .expect("reader");
        let raw_ef_batch = raw_ef_reader.next().expect("batch").expect("ok");
        let raw_ids_col = raw_ef_batch
            .column_by_name("top8_ids")
            .expect("col")
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .expect("list");
        let raw_ids_u8 = raw_ids_col
            .value(0)
            .as_any()
            .downcast_ref::<UInt8Array>()
            .expect("u8")
            .values()
            .to_vec();
        assert_eq!(raw_ids_u8, vec![4, 39, 255, 255, 255, 255, 255, 255]);

        // 3. [M-3] Backfill `h0_pass` updates ONLY `TrajectoryRole::PrimaryEpisode` rows (`0` and `1`),
        //    preserving counterfactual sibling (`2`) and baseline (`3`) verdicts intact!
        let updated = backfill_d1_h0_pass_parquet(&bdir, Some("repo__task-1"), Some("ep-1"), true)
            .expect("backfill");
        assert_eq!(updated, 2);
        let after_bf = read_d1_anchors_parquet(&resolve_d1_bundle_read_paths(&bdir).anchors_parquet)
            .expect("re-read");
        assert_eq!(after_bf[0].effective_h0_pass(), Some(true));
        assert_eq!(after_bf[1].effective_h0_pass(), Some(true));
        assert_eq!(after_bf[2].effective_h0_pass(), Some(true));
        assert_eq!(
            after_bf[3].effective_h0_pass(),
            Some(false),
            "cf_baseline h0_pass=false must not be clobbered by primary episode backfill"
        );

        // 4. [M-2] Legacy 26-column `anchors.parquet` (missing `repo_slug` & `trajectory_role`) reads cleanly:
        let full_batch = build_anchors_record_batch(&after_bf[..1]).expect("batch28");
        let legacy26_fields: Vec<Arc<Field>> = full_batch
            .schema()
            .fields()
            .iter()
            .take(26)
            .cloned()
            .collect();
        let legacy26_cols: Vec<ArrayRef> = full_batch.columns()[..26].to_vec();
        let legacy26_batch =
            RecordBatch::try_new(Arc::new(Schema::new(legacy26_fields)), legacy26_cols)
                .expect("legacy26 batch");
        let legacy26_path = tmp.path().join("legacy26_anchors.parquet");
        write_parquet_batch_atomic(&legacy26_batch, &legacy26_path).expect("write legacy26");
        let legacy_loaded = read_d1_anchors_parquet(&legacy26_path).expect("read legacy26");
        assert_eq!(legacy_loaded.len(), 1);
        assert_eq!(legacy_loaded[0].repo_slug, None);
        assert_eq!(legacy_loaded[0].trajectory_role, TrajectoryRole::PrimaryEpisode);

        // 5. Forbidden float-vector column must fail closed:
        let bad_schema = Schema::new(vec![
            Field::new("anchor_id", DataType::Int64, false),
            Field::new(
                "hidden_vec",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                true,
            ),
        ]);
        assert!(validate_zero_float_vector_columns(&bad_schema, "anchors.parquet", false).is_err());
    }

    #[test]
    fn d1_strict_arm_parsing_rejects_unpatched_while_accepting_canonical_arms() {
        // [control]: canonical arms parse cleanly across FromStr, normalize_d1_arm_name, and JSON serde.
        for (raw, expected) in [
            ("stock", D1ExperimentArm::Stock),
            ("sham", D1ExperimentArm::Sham),
            ("patch", D1ExperimentArm::Patch),
            ("exomonad", D1ExperimentArm::ExoMonad),
        ] {
            assert_eq!(normalize_d1_arm_name(raw).expect(raw), expected);
            let json_val = serde_json::json!({
                "anchor_id": 0,
                "run_id": "r1",
                "task_id": "t1",
                "arm": raw,
                "habitat": "swe",
                "actor_id": "root",
                "role_stance": "implementer",
                "turn_seq": 0,
                "anchor_kind": "cot_end_handoff",
                "tok_idx": 0,
                "channel": "edit",
                "mutated": true
            });
            let rec: D1AnchorRecord = serde_json::from_value(json_val).expect("deserialize arm");
            assert_eq!(rec.arm, expected);
            assert_eq!(rec.process_exit, ProcessExitState::NotSubprocess);
            assert_eq!(rec.exit_code(), None);
            assert_eq!(rec.tree_mutation, WorkspaceMutationState::Mutated);
            assert_eq!(rec.mutated(), Some(true));
            let round_tripped: D1AnchorRecord =
                serde_json::from_str(&serde_json::to_string(&rec).expect("ser")).expect("de");
            assert_eq!(round_tripped, rec);
        }

        // [witness]: `"unpatched"`, `"base"`, and empty strings fail closed across JSON & Parquet.
        for bad_arm in ["unpatched", "unpatched_stock", "base", "none", ""] {
            assert!(
                normalize_d1_arm_name(bad_arm).is_err(),
                "expected {bad_arm:?} to be rejected"
            );
            let bad_json = serde_json::json!({
                "anchor_id": 0,
                "run_id": "r1",
                "task_id": "t1",
                "arm": bad_arm
            });
            assert!(serde_json::from_value::<D1AnchorRecord>(bad_json).is_err());

            let tmp = tempfile::tempdir().expect("tempdir");
            let req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
                "anchors": [{
                    "anchor_id": 0,
                    "run_id": "r1",
                    "task_id": "t1",
                    "arm": bad_arm
                }],
                "site_visits": [47],
                "hidden_size": 8
            }))
            .expect("parse incoming");
            assert!(append_or_upsert_d1_bundle(&tmp.path().join("b"), &req).is_err());
        }
    }

    #[test]
    fn d1_incoming_anchor_try_from_and_expert_fire_parquet_json_fail_closed_guards() {
        // 1. `TryFrom<&D1AnchorRecord>` fails closed on Int32 overflow instead of `.ok()` -> `0`:
        let ok_rec = D1AnchorRecord {
            turn_seq: 7,
            process_exit: ProcessExitState::NotSubprocess,
            tree_mutation: WorkspaceMutationState::Mutated,
            episode_verdict: EpisodeH0Verdict::Passed,
            ..D1AnchorRecord::default()
        };
        let incoming = D1IncomingAnchor::try_from(&ok_rec).expect("valid TryFrom");
        assert_eq!(incoming.turn_seq, Some(7));
        assert_eq!(incoming.exit_code, None);
        assert_eq!(incoming.mutated, Some(true));
        assert_eq!(incoming.h0_pass, Some(true));

        let overflow_rec = D1AnchorRecord {
            turn_seq: u32::MAX,
            ..D1AnchorRecord::default()
        };
        assert!(D1IncomingAnchor::try_from(&overflow_rec).is_err());

        // 2. `D1ExpertFireRecord` JSON `Deserialize`: strips `255` sentinel padding (`[control]`)
        //    and rejects `>= 128 && != 255`, `visit_idx >= 48`, `layer >= 24` (`[witness]`):
        let padded_ef: D1ExpertFireRecord = serde_json::from_value(serde_json::json!({
            "anchor_id": 0,
            "visit_idx": 47,
            "layer": 23,
            "top8_ids": [4, 39, 255, 255, 255, 255, 255, 255],
            "top8_weights": [5.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }))
        .expect("padded expert fire");
        assert_eq!(
            padded_ef.top8_ids,
            vec![
                ExpertIndex::try_from(4).unwrap(),
                ExpertIndex::try_from(39).unwrap()
            ]
        );
        assert_eq!(padded_ef.top8_weights, vec![5.0, 3.0]);

        for bad_ef_json in [
            serde_json::json!({
                "anchor_id": 0, "visit_idx": 47, "layer": 23,
                "top8_ids": [128, 255, 255, 255, 255, 255, 255, 255],
                "top8_weights": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }),
            serde_json::json!({
                "anchor_id": 0, "visit_idx": 48, "layer": 23,
                "top8_ids": [4], "top8_weights": [1.0]
            }),
            serde_json::json!({
                "anchor_id": 0, "visit_idx": 47, "layer": 24,
                "top8_ids": [4], "top8_weights": [1.0]
            }),
        ] {
            assert!(serde_json::from_value::<D1ExpertFireRecord>(bad_ef_json).is_err());
        }

        // 3. Parquet `read_d1_expert_fires_parquet` rejects wrong FixedSizeList width, null bitmasks,
        //    non-finite weights, out-of-range visit/layer, and `>= 128 && != 255` expert indices:
        let tmp = tempfile::tempdir().expect("tempdir");

        // (a) Wrong FixedSizeList width (`4 != 8`):
        let bad_w_path = tmp.path().join("bad_width.parquet");
        let schema_w4 = Arc::new(Schema::new(vec![
            Field::new("anchor_id", DataType::Int64, false),
            Field::new("visit_idx", DataType::UInt8, false),
            Field::new("layer", DataType::UInt8, false),
            Field::new(
                "top8_ids",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), 4),
                false,
            ),
            Field::new(
                "top8_weights",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 4),
                false,
            ),
        ]));
        let batch_w4 = RecordBatch::try_new(
            schema_w4,
            vec![
                Arc::new(Int64Array::from(vec![0])),
                Arc::new(UInt8Array::from(vec![47])),
                Arc::new(UInt8Array::from(vec![23])),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::UInt8, false)),
                        4,
                        Arc::new(UInt8Array::from(vec![4, 255, 255, 255])),
                        None,
                    )
                    .unwrap(),
                ),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        4,
                        Arc::new(Float32Array::from(vec![1.0, 0.0, 0.0, 0.0])),
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        write_parquet_batch_atomic(&batch_w4, &bad_w_path).unwrap();
        assert!(read_d1_expert_fires_parquet(&bad_w_path).is_err());

        // (b) Null bitmask in `visit_idx` column:
        let null_vis_path = tmp.path().join("null_vis.parquet");
        let schema_null = Arc::new(Schema::new(vec![
            Field::new("anchor_id", DataType::Int64, false),
            Field::new("visit_idx", DataType::UInt8, true),
            Field::new("layer", DataType::UInt8, false),
            Field::new(
                "top8_ids",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), 8),
                false,
            ),
            Field::new(
                "top8_weights",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 8),
                false,
            ),
        ]));
        let batch_null = RecordBatch::try_new(
            schema_null,
            vec![
                Arc::new(Int64Array::from(vec![0])),
                Arc::new(UInt8Array::from(vec![None])),
                Arc::new(UInt8Array::from(vec![23])),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::UInt8, false)),
                        8,
                        Arc::new(UInt8Array::from(vec![4, 255, 255, 255, 255, 255, 255, 255])),
                        None,
                    )
                    .unwrap(),
                ),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        8,
                        Arc::new(Float32Array::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        write_parquet_batch_atomic(&batch_null, &null_vis_path).unwrap();
        assert!(read_d1_expert_fires_parquet(&null_vis_path).is_err());

        // (c) NaN weight inside `top8_weights`:
        let nan_path = tmp.path().join("nan_weight.parquet");
        let batch_nan = RecordBatch::try_new(
            d1_expert_fires_arrow_schema(),
            vec![
                Arc::new(Int64Array::from(vec![0])),
                Arc::new(UInt8Array::from(vec![47])),
                Arc::new(UInt8Array::from(vec![23])),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::UInt8, false)),
                        8,
                        Arc::new(UInt8Array::from(vec![4, 255, 255, 255, 255, 255, 255, 255])),
                        None,
                    )
                    .unwrap(),
                ),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        8,
                        Arc::new(Float32Array::from(vec![
                            f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        ])),
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        write_parquet_batch_atomic(&batch_nan, &nan_path).unwrap();
        assert!(read_d1_expert_fires_parquet(&nan_path).is_err());
    }

    #[test]
    fn d1_append_or_upsert_preserves_prepopulated_states_safetensors_across_first_and_next_episodes() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let bdir = tmp.path().join("gym_stream_bundle");
        let paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&bdir);
        std::fs::create_dir_all(&bdir).expect("mkdir");

        // 1. Episode 1: `GymTraceDeck`/worker pre-streams 2 non-zero BF16 rows into `states.safetensors`
        //    BEFORE `anchors.parquet` exists (`n_existing == 0`, `base_mlp.len() == 2 * 2 * 8 == 32`):
        let site_visits = vec![41_i16, 47_i16];
        let d = 8usize;
        let ep1_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let ep1_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -((i as f32) * 0.5 + 0.5)).collect();
        let ep1_hf: Vec<f32> = (0..(2 * d)).map(|i| (i as f32) * 0.125 + 2.0).collect();
        let pre_states_ep1 =
            D1StatesTensors::from_f32_slices(site_visits.clone(), 2, d, &ep1_mlp, &ep1_res, Some(&ep1_hf))
                .expect("pre_states_ep1");
        write_states_safetensors_atomic(&pre_states_ep1, &paths.states_safetensors)
            .expect("write pre-populated states.safetensors");
        assert!(!paths.anchors_parquet.exists());

        let ep1_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 0,
                    "run_id": "ep-stream-1",
                    "task_id": "repo__task-1",
                    "arm": "stock",
                    "actor_id": "root",
                    "turn_seq": 0,
                    "anchor_kind": "cot_end_handoff",
                    "channel": "rg"
                },
                {
                    "anchor_id": 1,
                    "run_id": "ep-stream-1",
                    "task_id": "repo__task-1",
                    "arm": "stock",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "cot_end_handoff",
                    "channel": "edit",
                    "mutated": true
                }
            ],
            "upsert_existing_ids": true
        }))
        .expect("parse ep1_req");

        append_or_upsert_d1_bundle(&bdir, &ep1_req)
            .expect("first anchors.parquet write over pre-populated states.safetensors");

        let (loaded_ep1, hydrated_ep1) = load_hydrated_d1_bundle(&bdir).expect("load ep1");
        assert_eq!(loaded_ep1.len(), 2);
        assert_eq!(hydrated_ep1.n_anchors, 2);
        let disk_st_ep1 =
            D1StatesTensors::read_from_safetensors_path(&paths.states_safetensors).expect("read st1");
        assert_eq!(disk_st_ep1.mlp_in_bf16, pre_states_ep1.mlp_in_bf16);
        assert_eq!(disk_st_ep1.resid_post_bf16, pre_states_ep1.resid_post_bf16);
        assert_eq!(disk_st_ep1.h_final_bf16, pre_states_ep1.h_final_bf16);
        assert!(!disk_st_ep1.extra_metadata.contains_key("state_provenance"));

        // 2. Episode 2: worker appends 1 more non-zero BF16 row directly to `states.safetensors`
        //    (`3` rows on disk while `anchors.parquet` still has `2`), then flushes Episode 2's anchor:
        let mut ep2_mlp = ep1_mlp.clone();
        ep2_mlp.extend((0..(2 * d)).map(|i| (i as f32) + 10.0));
        let mut ep2_res = ep1_res.clone();
        ep2_res.extend((0..(2 * d)).map(|i| -((i as f32) + 20.0)));
        let mut ep2_hf = ep1_hf.clone();
        ep2_hf.extend((0..d).map(|i| (i as f32) + 30.0));
        let pre_states_ep2 =
            D1StatesTensors::from_f32_slices(site_visits.clone(), 3, d, &ep2_mlp, &ep2_res, Some(&ep2_hf))
                .expect("pre_states_ep2");
        write_states_safetensors_atomic(&pre_states_ep2, &paths.states_safetensors)
            .expect("write 3-row states.safetensors");

        let ep2_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 2,
                    "run_id": "ep-stream-2",
                    "task_id": "repo__task-2",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 0,
                    "anchor_kind": "cot_end_handoff",
                    "channel": "bash",
                    "exit_code": 0,
                    "mutated": false
                }
            ],
            "upsert_existing_ids": true
        }))
        .expect("parse ep2_req");

        append_or_upsert_d1_bundle(&bdir, &ep2_req)
            .expect("second episode flush over pre-populated states.safetensors");

        let (loaded_ep2, hydrated_ep2) = load_hydrated_d1_bundle(&bdir).expect("load ep2");
        assert_eq!(loaded_ep2.len(), 3);
        assert_eq!(hydrated_ep2.n_anchors, 3);
        let disk_st_ep2 =
            D1StatesTensors::read_from_safetensors_path(&paths.states_safetensors).expect("read st2");
        assert_eq!(disk_st_ep2.mlp_in_bf16, pre_states_ep2.mlp_in_bf16);
        assert_eq!(disk_st_ep2.resid_post_bf16, pre_states_ep2.resid_post_bf16);
        assert_eq!(disk_st_ep2.h_final_bf16, pre_states_ep2.h_final_bf16);

        // 3. [witness]: Misaligned pre-populated `states.safetensors` (`5` rows vs `2` incoming anchors) fails closed:
        let bad_dir = tmp.path().join("misaligned_bundle");
        let bad_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&bad_dir);
        let bad_states = D1StatesTensors::zeros(site_visits, 5, d).expect("zeros 5");
        write_states_safetensors_atomic(&bad_states, &bad_paths.states_safetensors).expect("write bad");
        assert!(append_or_upsert_d1_bundle(&bad_dir, &ep1_req).is_err());
    }

    #[test]
    fn merge_episode_d1_bundle_into_root_rebases_interleaved_episodes_exact_1_to_1() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root_bdir = tmp.path().join("shared_root_bundle");
        let stage_a = root_bdir.join(".episodes_staging/ep-a");
        let stage_b = root_bdir.join(".episodes_staging/ep-b");
        let site_visits = vec![41_i16, 47_i16];
        let d = 8usize;

        // Simulate interleaved turn-by-turn streaming:
        // Step 1: Episode A streams Turn 0 states into `stage_a/states.safetensors`.
        let a_t0_mlp: Vec<f32> = (0..(2 * d)).map(|i| 100.0 + (i as f32)).collect();
        let a_t0_res: Vec<f32> = (0..(2 * d)).map(|i| -(100.0 + (i as f32))).collect();
        let stage_a_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&stage_a);
        write_states_safetensors_atomic(
            &D1StatesTensors::from_f32_slices(site_visits.clone(), 1, d, &a_t0_mlp, &a_t0_res, None)
                .expect("a_t0"),
            &stage_a_paths.states_safetensors,
        )
        .expect("write a_t0");

        // Step 2: While Episode A is running pytest, Episode B streams Turn 0 + Turn 1 into `stage_b`
        // AND finishes + merges into `root_bdir` FIRST!
        let b_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| 200.0 + (i as f32)).collect();
        let b_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -(200.0 + (i as f32))).collect();
        let stage_b_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&stage_b);
        write_states_safetensors_atomic(
            &D1StatesTensors::from_f32_slices(site_visits.clone(), 2, d, &b_mlp, &b_res, None)
                .expect("b_states"),
            &stage_b_paths.states_safetensors,
        )
        .expect("write b_states");
        let b_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 0,
                    "run_id": "ep-b",
                    "task_id": "repo__task-b",
                    "arm": "stock",
                    "actor_id": "root",
                    "turn_seq": 0,
                    "anchor_kind": "cot_end_handoff",
                    "channel": "rg",
                    "h0_pass": true
                },
                {
                    "anchor_id": 1,
                    "parent_anchor_id": 0,
                    "run_id": "ep-b",
                    "task_id": "repo__task-b",
                    "arm": "stock",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "cot_end_handoff",
                    "channel": "respond",
                    "h0_pass": true
                }
            ],
            "expert_fires": [
                { "anchor_id": 1, "visit_idx": 47, "layer": 23, "top8_ids": [7], "top8_weights": [1.5] }
            ],
            "attn_spans": [
                { "anchor_id": 0, "visit_idx": 47, "head_id": 0, "span_kind": "goal_clause_0", "attn_mass": 0.75 }
            ],
            "upsert_existing_ids": true
        }))
        .expect("b_req");
        append_or_upsert_d1_bundle(&stage_b, &b_req).expect("flush stage_b");
        let (_, remap_b) =
            merge_episode_d1_bundle_into_root(&stage_b, &root_bdir).expect("merge stage_b first");
        std::fs::remove_dir_all(&stage_b).expect("rm stage_b");
        assert_eq!(remap_b.get(&0), Some(&AnchorId::new(0)));
        assert_eq!(remap_b.get(&1), Some(&AnchorId::new(1)));

        // Step 3: Episode A finishes Turn 0 flush, streams Turn 1 + an aborted trailing row (3 rows -> truncated to 2),
        // flushes `stage_a`, and merges SECOND into `root_bdir` (`anchor_id` rebased to `2, 3`)!
        let mut a_all_mlp = a_t0_mlp;
        a_all_mlp.extend((0..(2 * d)).map(|i| 300.0 + (i as f32)));
        a_all_mlp.extend(vec![999.0_f32; 2 * d]); // orphaned trailing aborted-turn row
        let mut a_all_res = a_t0_res;
        a_all_res.extend((0..(2 * d)).map(|i| -(300.0 + (i as f32))));
        a_all_res.extend(vec![-999.0_f32; 2 * d]);
        write_states_safetensors_atomic(
            &D1StatesTensors::from_f32_slices(site_visits.clone(), 3, d, &a_all_mlp, &a_all_res, None)
                .expect("a_3rows"),
            &stage_a_paths.states_safetensors,
        )
        .expect("write a_3rows");
        assert!(
            truncate_d1_states_safetensors_to_anchors(&stage_a_paths.states_safetensors, 2)
                .expect("truncate orphan row")
        );

        let a_req = D1AppendBundleRequest::from_json_value(&serde_json::json!({
            "anchors": [
                {
                    "anchor_id": 0,
                    "run_id": "ep-a",
                    "task_id": "repo__task-a",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 0,
                    "anchor_kind": "cot_end_handoff",
                    "channel": "edit",
                    "mutated": true,
                    "h0_pass": false
                },
                {
                    "anchor_id": 1,
                    "parent_anchor_id": 0,
                    "run_id": "ep-a",
                    "task_id": "repo__task-a",
                    "arm": "patch",
                    "actor_id": "root",
                    "turn_seq": 1,
                    "anchor_kind": "k_div",
                    "channel": "bash",
                    "h0_pass": false
                }
            ],
            "expert_fires": [
                { "anchor_id": 0, "visit_idx": 41, "layer": 17, "top8_ids": [12], "top8_weights": [2.25] }
            ],
            "attn_spans": [
                { "anchor_id": 1, "visit_idx": 47, "head_id": 2, "span_kind": "goal_clause_1", "attn_mass": 0.5 }
            ],
            "upsert_existing_ids": true
        }))
        .expect("a_req");
        append_or_upsert_d1_bundle(&stage_a, &a_req).expect("flush stage_a");
        let (root_paths, remap_a) =
            merge_episode_d1_bundle_into_root(&stage_a, &root_bdir).expect("merge stage_a second");
        std::fs::remove_dir_all(&stage_a).expect("rm stage_a");
        assert_eq!(remap_a.get(&0), Some(&AnchorId::new(2)));
        assert_eq!(remap_a.get(&1), Some(&AnchorId::new(3)));

        let (anchors, hydrated) = load_hydrated_d1_bundle(&root_bdir).expect("load merged root");
        assert_eq!(anchors.len(), 4);
        assert_eq!(hydrated.n_anchors, 4);
        assert_eq!(anchors[0].run_id, "ep-b");
        assert_eq!(anchors[1].run_id, "ep-b");
        assert_eq!(
            anchors[1].parent_anchor_id,
            AnchorParent::ChildOf(AnchorId::new(0))
        );
        assert_eq!(anchors[2].run_id, "ep-a");
        assert_eq!(anchors[2].anchor_id, AnchorId::new(2));
        assert_eq!(anchors[3].run_id, "ep-a");
        assert_eq!(anchors[3].anchor_id, AnchorId::new(3));
        assert_eq!(
            anchors[3].parent_anchor_id,
            AnchorParent::ChildOf(AnchorId::new(2))
        );

        let ef = read_d1_expert_fires_parquet(&root_paths.expert_fires_parquet).expect("ef");
        assert_eq!(ef.len(), 2);
        assert_eq!(ef[0].anchor_id, AnchorId::new(1));
        assert_eq!(ef[1].anchor_id, AnchorId::new(2));

        let spans = read_d1_attn_spans_parquet(&root_paths.attn_spans_parquet).expect("spans");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].anchor_id, AnchorId::new(0));
        assert_eq!(spans[1].anchor_id, AnchorId::new(3));

        let st =
            D1StatesTensors::read_from_safetensors_path(&root_paths.states_safetensors).expect("st");
        let stride = 2 * d;
        assert_eq!(st.mlp_in_bf16[0].to_f32(), 200.0);
        assert_eq!(st.mlp_in_bf16[2 * stride].to_f32(), 100.0);
        assert_eq!(st.mlp_in_bf16[3 * stride].to_f32(), 300.0);
    }
}
