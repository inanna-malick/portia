//! Cartridge manifest edit-surface parser, worker `compute_dtype` qualification accumulator,
//! `bf16` sidecar tensor comparison helpers, and static-export physical verification bridge.

use super::physical_gate::{run_bf16_physical_gate_with_sha_fraction, PhysicalGateWithSha};
use super::ACTIVE_SILENT_MAX_LOGIT_TOL;
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint_with_family,
    ExportSafetensorsOptions,
};
use portia_compiler::find_latest_hf_snapshot;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::relay::protocol::{InspectBf16ForwardReply, InspectBf16ForwardRequest};
use portia_core::CartridgeBank;
use portia_runtime::{spawn_configured_worker, StdioQwenWorkerClient, WorkerTransport};
use safetensors::tensor::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

fn extract_native_replacement_layers(
    raw_doc: &serde_json::Value,
    path: &Path,
) -> Result<BTreeSet<usize>> {
    let mut layers = BTreeSet::new();
    for candidate in [
        raw_doc.get("native_slot_replacements"),
        raw_doc
            .get("manifest")
            .and_then(|m| m.get("native_slot_replacements")),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_null() {
            continue;
        }
        let arr = candidate.as_array().ok_or_else(|| {
            anyhow::anyhow!(
                "`native_slot_replacements` in {} must be a JSON array",
                path.display()
            )
        })?;
        for (idx, item) in arr.iter().enumerate() {
            let layer_u64 = item
                .get("layer_index")
                .or_else(|| item.get("layer_idx"))
                .or_else(|| item.get("layer"))
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "`native_slot_replacements[{idx}]` in {} missing integer `layer_index`",
                        path.display()
                    )
                })?;
            layers.insert(usize::try_from(layer_u64)?);
        }
    }
    Ok(layers)
}

pub(super) struct ParsedGateManifest {
    pub sha256: String,
    pub raw_doc: serde_json::Value,
    pub manifest: WireCartridgeManifestJson,
    pub layers: Vec<usize>,
    pub swept_banks: Vec<CartridgeBank>,
    pub has_widened_mlp_slots: bool,
    pub has_native_slot_replacements: bool,
    pub has_vocab_patches: bool,
    pub has_projected_dense_edits: bool,
}

impl ParsedGateManifest {
    pub fn needs_static_physical_gate(&self) -> bool {
        self.manifest.widened_slots == 0
            || self.has_native_slot_replacements
            || self.has_vocab_patches
            || self.has_projected_dense_edits
    }
}

fn extract_json_array_non_empty(
    raw_doc: &serde_json::Value,
    key: &str,
    path: &Path,
) -> Result<bool> {
    let mut non_empty = false;
    for candidate in [
        raw_doc.get(key),
        raw_doc.get("manifest").and_then(|m| m.get(key)),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_null() {
            continue;
        }
        let arr = candidate.as_array().ok_or_else(|| {
            anyhow::anyhow!("`{key}` in {} must be a JSON array", path.display())
        })?;
        if !arr.is_empty() {
            non_empty = true;
        }
    }
    Ok(non_empty)
}

pub(super) fn parse_gate_manifest(cartridge_path: &Path) -> Result<ParsedGateManifest> {
    let bytes = fs::read(cartridge_path)
        .with_context(|| format!("failed reading cartridge {}", cartridge_path.display()))?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let raw_doc: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed parsing JSON in {}", cartridge_path.display()))?;
    let manifest_val = raw_doc.get("manifest").unwrap_or(&raw_doc);
    let manifest: WireCartridgeManifestJson = serde_json::from_value(manifest_val.clone())
        .with_context(|| format!("failed parsing cartridge {}", cartridge_path.display()))?;

    let mut layers = BTreeSet::new();
    for &lk in manifest.permanent_static.keys() {
        layers.insert(lk.get());
    }
    let native_layers = extract_native_replacement_layers(&raw_doc, cartridge_path)?;
    let has_native_slot_replacements =
        extract_json_array_non_empty(&raw_doc, "native_slot_replacements", cartridge_path)?;
    let has_projected_dense_edits =
        extract_json_array_non_empty(&raw_doc, "projected_dense_edits", cartridge_path)?;
    layers.extend(native_layers.iter().copied());

    let mut has_explicit_base_bank = false;
    let mut named_banks = BTreeSet::new();
    for (bk, layer_map) in &manifest.banks {
        let bank = bk.bank();
        if bank == CartridgeBank::Base {
            has_explicit_base_bank = true;
        } else {
            named_banks.insert(bank);
        }
        for &lk in layer_map.keys() {
            layers.insert(lk.get());
        }
    }

    let has_vocab_patches = !manifest.vocab_patches.is_empty();
    let has_widened_mlp_slots = manifest.widened_slots > 0;

    let has_base_edits = !manifest.permanent_static.is_empty()
        || has_native_slot_replacements
        || has_vocab_patches
        || has_projected_dense_edits
        || has_explicit_base_bank;
    let mut swept_banks = Vec::new();
    if has_base_edits || named_banks.is_empty() {
        swept_banks.push(CartridgeBank::Base);
    }
    swept_banks.extend(named_banks);

    Ok(ParsedGateManifest {
        sha256,
        raw_doc,
        manifest,
        layers: layers.into_iter().collect(),
        swept_banks,
        has_widened_mlp_slots,
        has_native_slot_replacements,
        has_vocab_patches,
        has_projected_dense_edits,
    })
}

pub(super) fn normalize_worker_compute_dtype(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bfloat16" | "torch.bfloat16" | "bf16" => "bfloat16".to_string(),
        "float16" | "torch.float16" | "fp16" | "half" | "torch.half" => "float16".to_string(),
        "float32" | "torch.float32" | "fp32" | "float" => "float32".to_string(),
        other => other.to_string(),
    }
}

pub(super) struct DtypeObservationSummary {
    pub observed_dtype: Option<String>,
    pub observed_native_bf16: Option<bool>,
}

pub(super) struct ReplyDtypeAccumulator {
    saw_reply: bool,
    any_missing_dtype: bool,
    consistent_dtype: Option<String>,
    dtype_conflict: bool,
    all_native_true: bool,
    any_native_false: bool,
}

impl ReplyDtypeAccumulator {
    pub const fn new() -> Self {
        Self {
            saw_reply: false,
            any_missing_dtype: false,
            consistent_dtype: None,
            dtype_conflict: false,
            all_native_true: true,
            any_native_false: false,
        }
    }

    pub fn observe(&mut self, reply: &InspectBf16ForwardReply) {
        self.saw_reply = true;
        match reply
            .compute_dtype
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(raw_dt) => {
                let norm = normalize_worker_compute_dtype(raw_dt);
                match &self.consistent_dtype {
                    None => self.consistent_dtype = Some(norm),
                    Some(prev) if prev != &norm => self.dtype_conflict = true,
                    Some(_) => {}
                }
            }
            None => {
                self.any_missing_dtype = true;
            }
        }
        match reply.native_bf16_supported {
            Some(true) => {}
            Some(false) => {
                self.all_native_true = false;
                self.any_native_false = true;
            }
            None => {
                self.all_native_true = false;
            }
        }
    }

    pub fn finish(&self) -> DtypeObservationSummary {
        let observed_dtype = if !self.saw_reply || self.any_missing_dtype {
            None
        } else if self.dtype_conflict {
            Some("inconsistent_dtype".to_string())
        } else {
            self.consistent_dtype.clone()
        };
        let observed_native_bf16 = if !self.saw_reply {
            None
        } else if self.any_native_false {
            Some(false)
        } else if self.all_native_true {
            Some(true)
        } else {
            None
        };
        DtypeObservationSummary {
            observed_dtype,
            observed_native_bf16,
        }
    }
}

pub(super) struct DtypeQualificationVerdict {
    pub dtype_ok: bool,
    pub qualification_tier: String,
}

pub(super) fn classify_dtype_qualification(
    observed_dtype: Option<&str>,
    observed_native_bf16: Option<bool>,
    allow_fp16_dev: bool,
) -> DtypeQualificationVerdict {
    let Some(compute_dtype) = observed_dtype.map(str::trim).filter(|s| !s.is_empty()) else {
        return DtypeQualificationVerdict {
            dtype_ok: false,
            qualification_tier: "unqualified_missing_dtype".to_string(),
        };
    };
    let (dtype_ok, qualification_tier) = match compute_dtype {
        "bfloat16" => match observed_native_bf16 {
            Some(true) => (true, "qualified_bf16".to_string()),
            None if allow_fp16_dev => (true, "diagnostic_unverified_bf16".to_string()),
            None => (false, "unqualified_unverified_bf16".to_string()),
            Some(false) if allow_fp16_dev => (true, "diagnostic_emulated_bf16".to_string()),
            Some(false) => (false, "unqualified_emulated_bf16".to_string()),
        },
        "float16" if allow_fp16_dev => (true, "diagnostic_fp16".to_string()),
        "float16" => (false, "unqualified_fp16".to_string()),
        other => (false, format!("unqualified_{other}")),
    };
    DtypeQualificationVerdict {
        dtype_ok,
        qualification_tier,
    }
}

pub(super) fn verify_sidecar_logits_against_reply(
    sidecar_path: &Path,
    expected_seq_len: usize,
    measured_vocab_size: Option<usize>,
    reply: &InspectBf16ForwardReply,
) -> Result<()> {
    ensure!(
        expected_seq_len > 0,
        "expected_seq_len must be > 0 for sidecar {}",
        sidecar_path.display()
    );
    let bytes = fs::read(sidecar_path)
        .with_context(|| format!("failed reading bf16 sidecar {}", sidecar_path.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("corrupt bf16 sidecar {}: {e}", sidecar_path.display()))?;
    let t = st.tensor("logits").map_err(|e| {
        anyhow::anyhow!(
            "bf16 sidecar {} missing required `logits` tensor: {e}",
            sidecar_path.display()
        )
    })?;
    ensure!(
        t.dtype() == Dtype::BF16 && t.shape().len() == 2,
        "bf16 sidecar {} `logits` must be 2D BF16, got dtype={:?} shape={:?}",
        sidecar_path.display(),
        t.dtype(),
        t.shape()
    );
    let rows = t.shape()[0];
    let cols = t.shape()[1];
    ensure!(
        rows == expected_seq_len,
        "bf16 sidecar {} `logits` row count ({rows}) != prefix.len() ({expected_seq_len})",
        sidecar_path.display()
    );
    ensure!(
        cols > 0,
        "bf16 sidecar {} `logits` has 0 vocab columns",
        sidecar_path.display()
    );
    if let Some(exp_vocab) = measured_vocab_size {
        ensure!(
            cols == exp_vocab,
            "bf16 sidecar {} `logits` vocab width ({cols}) != measured_hello.vocab_size ({exp_vocab})",
            sidecar_path.display()
        );
    }
    let row_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("vocab byte width overflow ({cols})"))?;
    let expected_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow::anyhow!("logits byte size overflow ({rows} x {cols})"))?;
    ensure!(
        t.data().len() == expected_bytes,
        "bf16 sidecar {} `logits` byte length ({}) != expected ({expected_bytes})",
        sidecar_path.display(),
        t.data().len()
    );

    for (idx, chunk) in t.data().chunks_exact(2).enumerate() {
        let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f64();
        ensure!(
            v.is_finite(),
            "non-finite bf16 `logits` value ({v}) at flat index {idx} in {}",
            sidecar_path.display()
        );
    }

    let argmax_idx = reply.argmax_token_id as usize;
    ensure!(
        argmax_idx < cols,
        "reply.argmax_token_id ({argmax_idx}) out of bounds for sidecar `logits` vocab width ({cols}) in {}",
        sidecar_path.display()
    );

    let last_row_bytes = &t.data()[(rows - 1) * row_bytes..rows * row_bytes];
    let mut first_argmax_idx = 0usize;
    let mut max_val = f64::NEG_INFINITY;
    let mut tie_count = 0usize;
    let mut reported_val = f64::NEG_INFINITY;
    for (col_idx, chunk) in last_row_bytes.chunks_exact(2).enumerate() {
        let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f64();
        if col_idx == argmax_idx {
            reported_val = v;
        }
        if v > max_val {
            max_val = v;
            first_argmax_idx = col_idx;
            tie_count = 1;
        } else if v == max_val {
            tie_count += 1;
        }
    }
    ensure!(
        reported_val == max_val,
        "reply.argmax_token_id ({argmax_idx}, logit={reported_val}) disagrees with final-position sidecar max logit ({max_val} at token {first_argmax_idx}) in {}",
        sidecar_path.display()
    );
    let is_bf16_worker = reply
        .compute_dtype
        .as_deref()
        .map(normalize_worker_compute_dtype)
        .as_deref()
        == Some("bfloat16");
    if tie_count == 1 || (measured_vocab_size == Some(cols) && is_bf16_worker) {
        ensure!(
            argmax_idx == first_argmax_idx,
            "reply.argmax_token_id ({argmax_idx}) != recomputed final-position bf16 argmax ({first_argmax_idx}) in {}",
            sidecar_path.display()
        );
    }
    Ok(())
}

pub(super) fn sidecar_bf16_max_abs_diff(
    path_a: &Path,
    path_b: &Path,
    tensor_name: &str,
    expected_rows: usize,
) -> Option<f64> {
    if expected_rows == 0 {
        return None;
    }
    let bytes_a = fs::read(path_a).ok()?;
    let bytes_b = fs::read(path_b).ok()?;
    let st_a = SafeTensors::deserialize(&bytes_a).ok()?;
    let st_b = SafeTensors::deserialize(&bytes_b).ok()?;
    let ta = st_a.tensor(tensor_name).ok()?;
    let tb = st_b.tensor(tensor_name).ok()?;
    if ta.dtype() != Dtype::BF16
        || tb.dtype() != Dtype::BF16
        || ta.shape() != tb.shape()
        || ta.shape().len() != 2
        || ta.shape()[0] != expected_rows
        || ta.shape()[1] == 0
    {
        return None;
    }
    let expected_bytes = ta.shape()[0].checked_mul(ta.shape()[1])?.checked_mul(2)?;
    if ta.data().len() != expected_bytes || tb.data().len() != expected_bytes {
        return None;
    }
    let mut max_diff = 0.0_f64;
    for (ca, cb) in ta.data().chunks_exact(2).zip(tb.data().chunks_exact(2)) {
        let va = bf16::from_le_bytes([ca[0], ca[1]]).to_f64();
        let vb = bf16::from_le_bytes([cb[0], cb[1]]).to_f64();
        if !va.is_finite() || !vb.is_finite() {
            return None;
        }
        let diff = (va - vb).abs();
        if !diff.is_finite() {
            return None;
        }
        if diff > max_diff {
            max_diff = diff;
        }
    }
    Some(max_diff)
}

pub(super) fn sidecar_bf16_logits_bytes_equal(
    path_a: &Path,
    path_b: &Path,
    expected_rows: usize,
) -> Option<bool> {
    if expected_rows == 0 {
        return None;
    }
    let bytes_a = fs::read(path_a).ok()?;
    let bytes_b = fs::read(path_b).ok()?;
    let st_a = SafeTensors::deserialize(&bytes_a).ok()?;
    let st_b = SafeTensors::deserialize(&bytes_b).ok()?;
    let ta = st_a.tensor("logits").ok()?;
    let tb = st_b.tensor("logits").ok()?;
    if ta.dtype() != Dtype::BF16
        || tb.dtype() != Dtype::BF16
        || ta.shape() != tb.shape()
        || ta.shape().len() != 2
        || ta.shape()[0] != expected_rows
        || ta.shape()[1] == 0
    {
        return None;
    }
    let expected_bytes = ta.shape()[0].checked_mul(ta.shape()[1])?.checked_mul(2)?;
    if ta.data().len() != expected_bytes || tb.data().len() != expected_bytes {
        return None;
    }
    Some(ta.data() == tb.data())
}

fn sidecar_bf16_max_row_l2_diff(
    path_a: &Path,
    path_b: &Path,
    tensor_name: &str,
    expected_rows: usize,
) -> Option<f64> {
    if expected_rows == 0 {
        return None;
    }
    let bytes_a = fs::read(path_a).ok()?;
    let bytes_b = fs::read(path_b).ok()?;
    let st_a = SafeTensors::deserialize(&bytes_a).ok()?;
    let st_b = SafeTensors::deserialize(&bytes_b).ok()?;
    let ta = st_a.tensor(tensor_name).ok()?;
    let tb = st_b.tensor(tensor_name).ok()?;
    if ta.dtype() != Dtype::BF16
        || tb.dtype() != Dtype::BF16
        || ta.shape() != tb.shape()
        || ta.shape().len() != 2
        || ta.shape()[0] != expected_rows
        || ta.shape()[1] == 0
    {
        return None;
    }
    let cols = ta.shape()[1];
    let row_bytes = cols.checked_mul(2)?;
    let expected_bytes = ta.shape()[0].checked_mul(row_bytes)?;
    if ta.data().len() != expected_bytes || tb.data().len() != expected_bytes {
        return None;
    }
    let mut max_l2 = 0.0_f64;
    for (ra, rb) in ta
        .data()
        .chunks_exact(row_bytes)
        .zip(tb.data().chunks_exact(row_bytes))
    {
        let mut sum_sq = 0.0_f64;
        for (ca, cb) in ra.chunks_exact(2).zip(rb.chunks_exact(2)) {
            let va = bf16::from_le_bytes([ca[0], ca[1]]).to_f64();
            let vb = bf16::from_le_bytes([cb[0], cb[1]]).to_f64();
            if !va.is_finite() || !vb.is_finite() {
                return None;
            }
            let d = va - vb;
            sum_sq += d * d;
        }
        let row_l2 = sum_sq.sqrt();
        if !row_l2.is_finite() {
            return None;
        }
        if row_l2 > max_l2 {
            max_l2 = row_l2;
        }
    }
    Some(max_l2)
}

pub(super) fn verified_optional_mlp_input_row_l2_diff(
    stock_sidecar: &Path,
    active_sidecar: &Path,
    tensor_name: &str,
    expected_rows: usize,
) -> Result<Option<f64>> {
    let bytes_a = fs::read(stock_sidecar)
        .with_context(|| format!("failed reading stock sidecar {}", stock_sidecar.display()))?;
    let bytes_b = fs::read(active_sidecar)
        .with_context(|| format!("failed reading active sidecar {}", active_sidecar.display()))?;
    let st_a = SafeTensors::deserialize(&bytes_a)
        .map_err(|e| anyhow::anyhow!("corrupt stock sidecar {}: {e}", stock_sidecar.display()))?;
    let st_b = SafeTensors::deserialize(&bytes_b)
        .map_err(|e| anyhow::anyhow!("corrupt active sidecar {}: {e}", active_sidecar.display()))?;
    let has_a = st_a.names().contains(&tensor_name);
    let has_b = st_b.names().contains(&tensor_name);
    if !has_a && !has_b {
        return Ok(None);
    }
    let l2 = sidecar_bf16_max_row_l2_diff(stock_sidecar, active_sidecar, tensor_name, expected_rows)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid, shape-mismatched (expected {expected_rows} rows), or non-finite `{tensor_name}` bf16 tensor between {} and {}",
                stock_sidecar.display(),
                active_sidecar.display()
            )
        })?;
    Ok(Some(l2))
}

fn is_local_safetensors_checkpoint_dir(p: &Path) -> bool {
    if !p.join("config.json").is_file() {
        return false;
    }
    if p.join("model.safetensors").is_file() || p.join("model.safetensors.index.json").is_file() {
        return true;
    }
    fs::read_dir(p).is_ok_and(|entries| {
        entries.flatten().any(|e| {
            e.path().is_file()
                && e.path().extension().and_then(|s| s.to_str()) == Some("safetensors")
        })
    })
}

pub(super) fn try_resolve_local_bf16_gate_checkpoint_dir(
    worker: &StdioQwenWorkerClient,
    model_hint: Option<&str>,
) -> Option<PathBuf> {
    if let Some(raw_resolved) = worker
        .provenance
        .resolved_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = PathBuf::from(raw_resolved);
        if is_local_safetensors_checkpoint_dir(&p) {
            return Some(p);
        }
    }
    for cand in [model_hint, Some(worker.provenance.requested_model.as_str())]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = Path::new(cand);
        if is_local_safetensors_checkpoint_dir(p) {
            return Some(p.to_path_buf());
        }
    }
    None
}

pub(super) fn resolve_bf16_gate_checkpoint_dir(
    worker: &StdioQwenWorkerClient,
    model_hint: Option<&str>,
    manifest: &WireCartridgeManifestJson,
) -> Result<PathBuf> {
    if let Some(local) = try_resolve_local_bf16_gate_checkpoint_dir(worker, model_hint) {
        return Ok(local);
    }
    if let Some(raw_resolved) = worker
        .provenance
        .resolved_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = PathBuf::from(raw_resolved);
        ensure!(
            p.join("config.json").is_file(),
            "worker resolved_model_path {} is missing config.json",
            p.display()
        );
        return Ok(p);
    }
    for cand in [model_hint, Some(worker.provenance.requested_model.as_str())]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = Path::new(cand);
        if p.join("config.json").is_file() {
            return Ok(p.to_path_buf());
        }
        if let Some(snap) = find_latest_hf_snapshot(cand) {
            return Ok(snap);
        }
    }
    if let Ok(Some(fam)) = manifest.model_family() {
        if let Some(snap) = find_latest_hf_snapshot(fam) {
            return Ok(snap);
        }
    }
    bail!("bf16-gate requires a resolvable local checkpoint directory (`config.json` + `.safetensors`) to physically verify static/native/vocab cartridge edits")
}

fn unwrap_manifest_json_obj(
    raw_doc: &serde_json::Value,
    cartridge_path: &Path,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let mut base_val = raw_doc.get("manifest").unwrap_or(raw_doc).clone();
    let obj = base_val.as_object_mut().ok_or_else(|| {
        anyhow::anyhow!(
            "cartridge manifest in {} must be a JSON object",
            cartridge_path.display()
        )
    })?;
    for top_key in ["native_slot_replacements", "projected_dense_edits"] {
        if !obj.contains_key(top_key) {
            if let Some(v) = raw_doc.get(top_key) {
                obj.insert(top_key.to_string(), v.clone());
            }
        }
    }
    Ok(obj.clone())
}

fn fold_physical_gate_eval(dst: &mut PhysicalGateWithSha, cand: PhysicalGateWithSha) {
    let a = &mut dst.report.active_vs_zero_widen;
    let b = &cand.report.active_vs_zero_widen;
    a.max_abs_logit_diff_vs_control = a
        .max_abs_logit_diff_vs_control
        .max(b.max_abs_logit_diff_vs_control);
    a.argmax_match_fraction = a.argmax_match_fraction.min(b.argmax_match_fraction);
    a.pos0_exact_zero_fraction = a.pos0_exact_zero_fraction.min(b.pos0_exact_zero_fraction);
    a.pos0_tol_1e5_fraction = a.pos0_tol_1e5_fraction.min(b.pos0_tol_1e5_fraction);
    a.exact_logits_sha256_match_fraction = a
        .exact_logits_sha256_match_fraction
        .min(b.exact_logits_sha256_match_fraction);
    a.max_protected_proj_frob = a.max_protected_proj_frob.max(b.max_protected_proj_frob);
    a.restored_input_direct_delta_l2 = a
        .restored_input_direct_delta_l2
        .max(b.restored_input_direct_delta_l2);
    a.upstream_drift_mediated_l2 = a
        .upstream_drift_mediated_l2
        .max(b.upstream_drift_mediated_l2);
    a.bit_identical_all_positions &= b.bit_identical_all_positions;
    a.tolerance_gate_holds &= b.tolerance_gate_holds;

    dst.report.bit_identical_all_positions &= cand.report.bit_identical_all_positions;
    dst.report.tolerance_gate_holds &= cand.report.tolerance_gate_holds;
    dst.report.gate_holds &= cand.report.gate_holds;
    dst.exact_logits_sha256_match_fraction = dst
        .exact_logits_sha256_match_fraction
        .min(cand.exact_logits_sha256_match_fraction);
}

pub(super) struct StaticExportPhysicalGateInput<'a> {
    pub stock_ckpt_dir: &'a Path,
    pub explicit_exported_dir: Option<&'a Path>,
    pub cartridge_path: &'a Path,
    pub parsed: &'a ParsedGateManifest,
    pub model_family_hint: Option<&'a str>,
    pub prefix_token_batches: &'a [Vec<u32>],
    pub effective_layers: &'a [usize],
    pub stock_replies: &'a [InspectBf16ForwardReply],
    pub stock_sidecars: &'a [PathBuf],
    pub mounted_sidecars_by_bank: &'a BTreeMap<CartridgeBank, Vec<PathBuf>>,
    pub mounted_replies_by_bank: &'a BTreeMap<CartridgeBank, Vec<InspectBf16ForwardReply>>,
}

pub(super) fn run_static_export_physical_gate_for_manifest(
    input: &StaticExportPhysicalGateInput<'_>,
    dtype_acc: &mut ReplyDtypeAccumulator,
) -> Result<PhysicalGateWithSha> {
    let export_tmp = tempfile::tempdir().context("failed creating bf16 physical export tempdir")?;
    let zw_dir = export_tmp.path().join("zero_widen_ref");
    let effective_family: Option<String> = input
        .model_family_hint
        .map(str::to_owned)
        .or_else(|| input.parsed.manifest.model_family().ok().flatten().map(str::to_owned));

    let zw_slots = NonZeroUsize::new(input.parsed.manifest.widened_slots.max(1)).expect("non-zero");
    export_zero_widen_checkpoint_with_family(
        input.stock_ckpt_dir,
        &zw_dir,
        zw_slots,
        true,
        effective_family.as_deref(),
    )
    .with_context(|| {
        format!(
            "failed exporting zero-widen reference checkpoint from {}",
            input.stock_ckpt_dir.display()
        )
    })?;

    let (primary_export_dir, primary_mounted_bank, mut phys_eval): (
        PathBuf,
        CartridgeBank,
        PhysicalGateWithSha,
    ) = if let Some(exp_dir) = input.explicit_exported_dir {
        let pe = run_bf16_physical_gate_with_sha_fraction(
            input.stock_ckpt_dir,
            &zw_dir,
            exp_dir,
            None,
        )?;
        let bank = input
            .parsed
            .swept_banks
            .iter()
            .copied()
            .find(|&b| b != CartridgeBank::Base)
            .unwrap_or(CartridgeBank::Base);
        (exp_dir.to_path_buf(), bank, pe)
    } else {
        let has_any_widened_entries = input
            .parsed
            .manifest
            .permanent_static
            .values()
            .any(|v| !v.is_empty())
            || input
                .parsed
                .manifest
                .banks
                .values()
                .any(|m| m.values().any(|v| !v.is_empty()));

        if !has_any_widened_entries {
            let effective_cart_json = if input.parsed.raw_doc.get("manifest").is_some() {
                let obj = unwrap_manifest_json_obj(&input.parsed.raw_doc, input.cartridge_path)?;
                let unwrapped_path = export_tmp.path().join("unwrapped_manifest.json");
                fs::write(
                    &unwrapped_path,
                    serde_json::to_vec(&serde_json::Value::Object(obj))?,
                )
                .context("failed writing unwrapped cartridge JSON")?;
                unwrapped_path
            } else {
                input.cartridge_path.to_path_buf()
            };
            let active_dir = export_tmp.path().join("active_static_export");
            let export_opts = ExportSafetensorsOptions {
                static_only: true,
                launch_options: WorkerLaunchOptions {
                    model_family: effective_family.clone(),
                    allow_cartridge_model_mismatch: false,
                    ..Default::default()
                },
                ..Default::default()
            };
            export_cartridge_to_safetensors_dir_with_receipt(
                input.stock_ckpt_dir,
                &effective_cart_json,
                &active_dir,
                &[],
                true,
                &export_opts,
            )
            .with_context(|| {
                format!(
                    "failed exporting static/native/vocab cartridge {} onto {}",
                    input.cartridge_path.display(),
                    input.stock_ckpt_dir.display()
                )
            })?;
            let pe = run_bf16_physical_gate_with_sha_fraction(
                input.stock_ckpt_dir,
                &zw_dir,
                &active_dir,
                None,
            )?;
            (active_dir, CartridgeBank::Base, pe)
        } else {
            let full_obj = unwrap_manifest_json_obj(&input.parsed.raw_doc, input.cartridge_path)?;
            let (base_for_widen, base_changed, widened_cart_json) = if input
                .parsed
                .has_native_slot_replacements
                || input.parsed.has_projected_dense_edits
            {
                let mut native_slice = full_obj.clone();
                native_slice.insert("widened_slots".to_string(), serde_json::json!(0));
                native_slice.insert("banks".to_string(), serde_json::json!({}));
                native_slice.insert("permanent_static".to_string(), serde_json::json!({}));
                native_slice.insert("vocab_patches".to_string(), serde_json::json!([]));
                let native_slice_path = export_tmp.path().join("native_dense_stage_slice.json");
                fs::write(
                    &native_slice_path,
                    serde_json::to_vec(&serde_json::Value::Object(native_slice))?,
                )
                .context("failed writing native/dense stage slice JSON")?;
                let native_stage_dir = export_tmp.path().join("native_dense_stage_ckpt");
                export_cartridge_to_safetensors_dir_with_receipt(
                    input.stock_ckpt_dir,
                    &native_slice_path,
                    &native_stage_dir,
                    &[],
                    true,
                    &ExportSafetensorsOptions {
                        static_only: true,
                        launch_options: WorkerLaunchOptions {
                            model_family: effective_family.clone(),
                            allow_cartridge_model_mismatch: false,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .with_context(|| {
                    format!(
                        "failed staging native/dense edits from {} onto {}",
                        input.cartridge_path.display(),
                        input.stock_ckpt_dir.display()
                    )
                })?;

                let mut widen_slice = full_obj;
                widen_slice.remove("native_slot_replacements");
                widen_slice.remove("projected_dense_edits");
                let widen_slice_path = export_tmp.path().join("widened_stage_slice.json");
                fs::write(
                    &widen_slice_path,
                    serde_json::to_vec(&serde_json::Value::Object(widen_slice))?,
                )
                .context("failed writing widened stage slice JSON")?;
                (native_stage_dir, true, widen_slice_path)
            } else if input.parsed.raw_doc.get("manifest").is_some() {
                let unwrapped_path = export_tmp.path().join("unwrapped_widened_manifest.json");
                fs::write(
                    &unwrapped_path,
                    serde_json::to_vec(&serde_json::Value::Object(full_obj))?,
                )
                .context("failed writing unwrapped widened cartridge JSON")?;
                (input.stock_ckpt_dir.to_path_buf(), false, unwrapped_path)
            } else {
                (
                    input.stock_ckpt_dir.to_path_buf(),
                    false,
                    input.cartridge_path.to_path_buf(),
                )
            };

            let named_banks: Vec<CartridgeBank> = input
                .parsed
                .swept_banks
                .iter()
                .copied()
                .filter(|&b| b != CartridgeBank::Base)
                .collect();

            if named_banks.is_empty() {
                let active_dir = export_tmp.path().join("active_widened_export");
                export_cartridge_to_safetensors_dir_with_receipt(
                    &base_for_widen,
                    &widened_cart_json,
                    &active_dir,
                    &[],
                    true,
                    &ExportSafetensorsOptions {
                        static_only: false,
                        launch_options: WorkerLaunchOptions {
                            model_family: effective_family.clone(),
                            allow_cartridge_model_mismatch: base_changed,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .with_context(|| {
                    format!(
                        "failed exporting full widened cartridge {} onto {}",
                        input.cartridge_path.display(),
                        base_for_widen.display()
                    )
                })?;
                let pe = run_bf16_physical_gate_with_sha_fraction(
                    input.stock_ckpt_dir,
                    &zw_dir,
                    &active_dir,
                    None,
                )?;
                (active_dir, CartridgeBank::Base, pe)
            } else {
                let mut combined_pe: Option<PhysicalGateWithSha> = None;
                let mut first_dir: Option<PathBuf> = None;
                for (b_ord, &bank) in named_banks.iter().enumerate() {
                    let bank_dir = export_tmp
                        .path()
                        .join(format!("active_widened_bank_{b_ord:02}"));
                    let inc = [bank.wire_key().to_string()];
                    export_cartridge_to_safetensors_dir_with_receipt(
                        &base_for_widen,
                        &widened_cart_json,
                        &bank_dir,
                        &inc,
                        true,
                        &ExportSafetensorsOptions {
                            static_only: false,
                            launch_options: WorkerLaunchOptions {
                                model_family: effective_family.clone(),
                                allow_cartridge_model_mismatch: base_changed,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                    )
                    .with_context(|| {
                        format!(
                            "failed exporting full widened bank {} from {} onto {}",
                            bank.wire_key(),
                            input.cartridge_path.display(),
                            base_for_widen.display()
                        )
                    })?;
                    let bank_pe = run_bf16_physical_gate_with_sha_fraction(
                        input.stock_ckpt_dir,
                        &zw_dir,
                        &bank_dir,
                        None,
                    )?;
                    match &mut combined_pe {
                        None => combined_pe = Some(bank_pe),
                        Some(acc) => fold_physical_gate_eval(acc, bank_pe),
                    }
                    if first_dir.is_none() {
                        first_dir = Some(bank_dir);
                    }
                }
                (
                    first_dir.expect("named_banks non-empty"),
                    named_banks[0],
                    combined_pe.expect("named_banks non-empty"),
                )
            }
        }
    };

    let active_model_str = primary_export_dir.to_string_lossy();
    let launch_opts = WorkerLaunchOptions {
        model_family: effective_family,
        ..Default::default()
    };
    let mut active_worker = spawn_configured_worker(
        active_model_str.as_ref(),
        Some(Path::new("none")),
        None,
        "none",
        true,
        &launch_opts,
    )
    .with_context(|| {
        format!(
            "failed spawning worker on exported checkpoint {}",
            primary_export_dir.display()
        )
    })?;
    let exp_measured_vocab = active_worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|h| h.vocab_size);
    let mut exp_argmax_matches = 0usize;
    let mut exp_sha_matches = 0usize;
    let mut exp_max_logit_diff = 0.0_f64;
    let mounted_sidecars = input.mounted_sidecars_by_bank.get(&primary_mounted_bank);
    let mounted_replies = input.mounted_replies_by_bank.get(&primary_mounted_bank);
    let mut em_max_diff: Option<f64> = None;
    let mut em_all_bit_identical = true;

    for (idx, batch) in input.prefix_token_batches.iter().enumerate() {
        let exp_sc = export_tmp
            .path()
            .join(format!("exported_active_p{idx:04}.safetensors"));
        let exp_reply = WorkerTransport::inspect_bf16_forward(
            &mut active_worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: input.effective_layers.to_vec(),
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(exp_sc.clone()),
                return_layer_inputs_inline: false,
                top_k_logits: 16,
            },
        )
        .with_context(|| {
            format!("exported active inspect_bf16_forward failed on prefix {idx}")
        })?;
        dtype_acc.observe(&exp_reply);
        verify_sidecar_logits_against_reply(&exp_sc, batch.len(), exp_measured_vocab, &exp_reply)
            .with_context(|| {
                format!("exported active bf16 `logits` sidecar failed validation on prefix {idx}")
            })?;
        let diff = sidecar_bf16_max_abs_diff(
            &input.stock_sidecars[idx],
            &exp_sc,
            "logits",
            batch.len(),
        )
        .ok_or_else(|| {
            anyhow::anyhow!(
                "exported active bf16 `logits` sidecar mismatch or non-finite values on prefix {idx}"
            )
        })?;
        let bytes_eq =
            sidecar_bf16_logits_bytes_equal(&input.stock_sidecars[idx], &exp_sc, batch.len())
                .unwrap_or(false);
        exp_max_logit_diff = exp_max_logit_diff.max(diff);
        if exp_reply.argmax_token_id == input.stock_replies[idx].argmax_token_id {
            exp_argmax_matches += 1;
        }
        if diff == 0.0
            && bytes_eq
            && !input.stock_replies[idx].full_logits_sha256.is_empty()
            && exp_reply.full_logits_sha256 == input.stock_replies[idx].full_logits_sha256
        {
            exp_sha_matches += 1;
        }

        if let (Some(m_scs), Some(m_reps)) = (mounted_sidecars, mounted_replies) {
            if let (Some(m_sc), Some(m_rep)) = (m_scs.get(idx), m_reps.get(idx)) {
                let m_diff = sidecar_bf16_max_abs_diff(m_sc, &exp_sc, "logits", batch.len())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "exported vs mounted bf16 `logits` sidecar mismatch on prefix {idx}"
                        )
                    })?;
                let m_bytes_eq =
                    sidecar_bf16_logits_bytes_equal(m_sc, &exp_sc, batch.len()).unwrap_or(false);
                em_max_diff = Some(em_max_diff.map_or(m_diff, |prev| prev.max(m_diff)));
                if m_diff != 0.0
                    || !m_bytes_eq
                    || m_rep.full_logits_sha256.is_empty()
                    || exp_reply.full_logits_sha256 != m_rep.full_logits_sha256
                {
                    em_all_bit_identical = false;
                }
            }
        }
    }
    let n_f64 = input.prefix_token_batches.len().max(1) as f64;
    let exp_argmax_frac = (exp_argmax_matches as f64) / n_f64;
    let exp_sha_frac = (exp_sha_matches as f64) / n_f64;
    let exp_bit_identical =
        exp_max_logit_diff == 0.0 && exp_sha_matches == input.prefix_token_batches.len();

    phys_eval
        .report
        .active_vs_zero_widen
        .max_abs_logit_diff_vs_control = phys_eval
        .report
        .active_vs_zero_widen
        .max_abs_logit_diff_vs_control
        .max(exp_max_logit_diff);
    phys_eval.report.active_vs_zero_widen.argmax_match_fraction = phys_eval
        .report
        .active_vs_zero_widen
        .argmax_match_fraction
        .min(exp_argmax_frac);
    phys_eval
        .report
        .active_vs_zero_widen
        .exact_logits_sha256_match_fraction = phys_eval
        .report
        .active_vs_zero_widen
        .exact_logits_sha256_match_fraction
        .min(exp_sha_frac);
    phys_eval
        .report
        .active_vs_zero_widen
        .bit_identical_all_positions &= exp_bit_identical;
    phys_eval.report.bit_identical_all_positions &= exp_bit_identical;

    if exp_max_logit_diff > ACTIVE_SILENT_MAX_LOGIT_TOL || exp_argmax_frac < 0.99 {
        phys_eval.report.active_vs_zero_widen.tolerance_gate_holds = false;
        phys_eval.report.tolerance_gate_holds = false;
        phys_eval.report.gate_holds = false;
    }
    phys_eval.exact_logits_sha256_match_fraction =
        phys_eval.exact_logits_sha256_match_fraction.min(exp_sha_frac);
    phys_eval.exported_vs_mounted_max_abs_logit_diff = em_max_diff;
    phys_eval.exported_vs_mounted_bit_identical = em_all_bit_identical;

    Ok(phys_eval)
}
