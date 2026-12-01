use super::*;

pub(in super::super) fn verify_sidecar_logits_against_reply(
    sidecar_path: &Path,
    expected_seq_len: usize,
    effective_vocab_size: Option<usize>,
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
    if let Some(exp_vocab) = effective_vocab_size {
        ensure!(
            cols == exp_vocab,
            "bf16 sidecar {} `logits` vocab width ({cols}) != effective tokenizer size ({exp_vocab})",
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
    if tie_count == 1 || (effective_vocab_size == Some(cols) && is_bf16_worker) {
        ensure!(
            argmax_idx == first_argmax_idx,
            "reply.argmax_token_id ({argmax_idx}) != recomputed final-position bf16 argmax ({first_argmax_idx}) in {}",
            sidecar_path.display()
        );
    }
    Ok(())
}

pub(in super::super) fn sidecar_bf16_max_abs_diff(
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

pub(in super::super) fn sidecar_bf16_logits_bytes_equal(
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

pub(in super::super) fn verified_optional_mlp_input_row_l2_diff(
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
