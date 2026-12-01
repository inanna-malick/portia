//! Physical `.safetensors` checkpoint `bf16` bisimulation & layer-restoration gate (`Brick 2B5`).

use super::physical_forward::{
    dot_f64, ensure_finite_slice, forward_layer_seq, l2_norm, load_layer_subblock,
    orthonormal_basis_from_vectors, proj_frob_state_matrix_delta, proj_frob_w_down_cols_delta,
    rms_norm_bf16_vec, round_vec_bf16_checked, LoadedAttnSubblock,
};
use super::{
    Bf16PhysicalGateArmReceipt, Bf16PhysicalGateReport, ACTIVE_SILENT_MAX_LOGIT_TOL,
    static_silent_background_prefixes, POS0_TOL_1E5, PROTECTED_PROJ_FROB_TOL,
    WU_STREAM_CHUNK_ROWS, ZERO_WIDEN_MAX_LOGIT_TOL,
};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use portia_compiler::export_safetensors::{
    ExportSafetensorsReceipt, PORTIA_EXPORT_RECEIPT_SCHEMA_V1,
};
use portia_compiler::{
    effective_rmsnorm_scale, inspect_exact_safetensor_matrix_2d_shape, load_exact_safetensor_f64,
    load_exact_selective_bf16_rows, resolve_checkpoint_layout, Qwen35CheckpointConfig,
    ResolvedCheckpointLayout,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub(super) struct PhysicalGateWithSha {
    emitted_banks: Option<Vec<String>>,
    pub report: Bf16PhysicalGateReport,
    pub exact_logits_sha256_match_fraction: f64,
    pub exported_vs_mounted_max_abs_logit_diff: Option<f64>,
    pub exported_vs_mounted_bit_identical: bool,
}

impl PhysicalGateWithSha {
    pub(super) fn export_bank(
        &self,
        expected: &[portia_core::CartridgeBank],
    ) -> Result<portia_core::CartridgeBank> {
        use portia_core::CartridgeBank;
        let bank = match self.emitted_banks.as_deref() {
            Some(emitted) => {
                let mut banks = emitted
                    .iter()
                    .filter_map(|key| CartridgeBank::from_wire_key(key));
                let bank = banks.next().unwrap_or(CartridgeBank::Base);
                ensure!(
                    banks.next().is_none(),
                    "export combines multiple switchable banks"
                );
                bank
            }
            None => {
                let [only] = expected else {
                    bail!("an explicit checkpoint for a multibank gate requires an export receipt declaring its bank");
                };
                *only
            }
        };
        ensure!(
            expected.contains(&bank),
            "exported bank {} is absent from the source manifest",
            bank.wire_key()
        );
        Ok(bank)
    }
}

struct PhysicalArmEval {
    receipt: Bf16PhysicalGateArmReceipt,
    exact_logits_sha256_match_fraction: f64,
}

fn verify_optional_export_receipt(
    dir: &Path,
    expected_placement_prefix: Option<&str>,
) -> Result<Option<ExportSafetensorsReceipt>> {
    let receipt_path = dir.join("portia_export_receipt.json");
    if !receipt_path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&receipt_path)
        .with_context(|| format!("failed to read {}", receipt_path.display()))?;
    let receipt: ExportSafetensorsReceipt = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse {}", receipt_path.display()))?;
    if receipt.schema_version != PORTIA_EXPORT_RECEIPT_SCHEMA_V1 {
        bail!(
            "unsupported export receipt schema_version {:?} in {}",
            receipt.schema_version,
            receipt_path.display()
        );
    }
    if let Some(expected) = expected_placement_prefix {
        if !receipt.placement_kind.starts_with(expected) {
            bail!(
                "unexpected placement_kind {:?} in {} (expected prefix {expected:?})",
                receipt.placement_kind,
                receipt_path.display()
            );
        }
    }
    if receipt.patch_receipt.shards.is_empty() {
        bail!("empty patch_receipt.shards in {}", receipt_path.display());
    }
    for shard in &receipt.patch_receipt.shards {
        let shard_path = dir.join(&shard.filename);
        let bytes = fs::read(&shard_path).with_context(|| {
            format!(
                "missing shard {} referenced by {}",
                shard_path.display(),
                receipt_path.display()
            )
        })?;
        let digest = hex::encode(Sha256::digest(&bytes));
        if digest != shard.sha256 {
            bail!(
                "shard SHA-256 mismatch for {}: receipt={} disk={digest}",
                shard_path.display(),
                shard.sha256
            );
        }
    }
    Ok(Some(receipt))
}

fn load_prefix_embeddings(
    dir: &Path,
    embed_key: &str,
    prefixes: &[Vec<usize>],
) -> Result<Vec<Vec<Vec<f64>>>> {
    let unique_ids: Vec<usize> = prefixes
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let table = load_exact_selective_bf16_rows(dir, embed_key, &unique_ids)?;
    prefixes
        .iter()
        .map(|seq| {
            seq.iter()
                .map(|tok| {
                    let row = table
                        .get(tok)
                        .ok_or_else(|| anyhow::anyhow!("missing embedding row {tok}"))?;
                    round_vec_bf16_checked(row, "prefix embedding")
                })
                .collect()
        })
        .collect()
}

fn eval_bf16_arm(
    arm_name: &str,
    ctrl_dir: &Path,
    ctrl_cfg: &Qwen35CheckpointConfig,
    ctrl_layout: &ResolvedCheckpointLayout,
    arm_dir: &Path,
    effective_vocab_size: usize,
    prefixes: &[Vec<usize>],
) -> Result<PhysicalArmEval> {
    let arm_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(arm_dir)?;
    let arm_layout = resolve_checkpoint_layout(arm_dir, &arm_cfg)?;
    if arm_cfg.d_model != ctrl_cfg.d_model
        || arm_cfg.num_hidden_layers != ctrl_cfg.num_hidden_layers
    {
        bail!(
            "arm {arm_name} topology (d={}, L={}) mismatches control (d={}, L={})",
            arm_cfg.d_model,
            arm_cfg.num_hidden_layers,
            ctrl_cfg.d_model,
            ctrl_cfg.num_hidden_layers
        );
    }

    let mut x0_seqs = load_prefix_embeddings(ctrl_dir, &ctrl_layout.embed_tensor_key, prefixes)?;
    let mut x1_seqs = load_prefix_embeddings(arm_dir, &arm_layout.embed_tensor_key, prefixes)?;

    let mut max_protected_proj_frob = 0.0_f64;
    let mut restored_input_direct_delta_l2 = 0.0_f64;
    let mut upstream_drift_mediated_l2 = 0.0_f64;

    for layer_idx in 0..ctrl_cfg.num_hidden_layers {
        let (ctrl_attn, ctrl_mlp) = load_layer_subblock(ctrl_dir, ctrl_cfg, ctrl_layout, layer_idx)?;
        let (arm_attn, arm_mlp) = load_layer_subblock(arm_dir, &arm_cfg, &arm_layout, layer_idx)?;

        let mut pos0_attn_in_vecs = Vec::with_capacity(prefixes.len());
        let mut pos0_o_in_vecs = Vec::with_capacity(prefixes.len());
        let mut pos0_mlp_act_vecs = Vec::with_capacity(prefixes.len());

        let m_max = ctrl_mlp.intermediate_size.max(arm_mlp.intermediate_size);

        for p in 0..prefixes.len() {
            let y00 = forward_layer_seq(&ctrl_attn, &ctrl_mlp, ctrl_cfg.rms_norm_eps, &x0_seqs[p])?;
            let y10 = forward_layer_seq(&arm_attn, &arm_mlp, arm_cfg.rms_norm_eps, &x0_seqs[p])?;
            let y11 = forward_layer_seq(&arm_attn, &arm_mlp, arm_cfg.rms_norm_eps, &x1_seqs[p])?;

            for pos in 0..x0_seqs[p].len() {
                let direct_vec: Vec<f64> = y10.out_seq[pos]
                    .iter()
                    .zip(y00.out_seq[pos].iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                ensure_finite_slice(&direct_vec, "restored_input_direct_delta")?;
                let direct_l2 = l2_norm(&direct_vec);
                ensure!(
                    direct_l2.is_finite(),
                    "non-finite restored_input_direct_delta_l2 ({direct_l2}) at layer {layer_idx}"
                );
                if direct_l2 > restored_input_direct_delta_l2 {
                    restored_input_direct_delta_l2 = direct_l2;
                }

                let drift_vec: Vec<f64> = y11.out_seq[pos]
                    .iter()
                    .zip(x1_seqs[p][pos].iter())
                    .zip(y10.out_seq[pos].iter().zip(x0_seqs[p][pos].iter()))
                    .map(|((&y11_i, &x1_i), (&y10_i, &x0_i))| (y11_i - x1_i) - (y10_i - x0_i))
                    .collect();
                ensure_finite_slice(&drift_vec, "upstream_drift_mediated")?;
                let drift_l2 = l2_norm(&drift_vec);
                ensure!(
                    drift_l2.is_finite(),
                    "non-finite upstream_drift_mediated_l2 ({drift_l2}) at layer {layer_idx}"
                );
                if drift_l2 > upstream_drift_mediated_l2 {
                    upstream_drift_mediated_l2 = drift_l2;
                }
            }

            pos0_attn_in_vecs.push(y00.pos0_attn_norm_in);
            if !y00.pos0_o_proj_in.is_empty() {
                pos0_o_in_vecs.push(y00.pos0_o_proj_in);
            }
            ensure_finite_slice(&y10.pos0_mlp_act_in, "pos0_mlp_act_in")?;
            let mut padded_act = vec![0.0_f64; m_max];
            for (slot, &v) in y10.pos0_mlp_act_in.iter().enumerate() {
                padded_act[slot] = v;
            }
            pos0_mlp_act_vecs.push(padded_act);

            x0_seqs[p] = y00.out_seq;
            x1_seqs[p] = y11.out_seq;
        }

        let q_attn = orthonormal_basis_from_vectors(&pos0_attn_in_vecs, ctrl_cfg.d_model)?;
        if let (
            LoadedAttnSubblock::FullGqa { attn: c_a, .. },
            LoadedAttnSubblock::FullGqa { attn: a_a, .. },
        ) = (&ctrl_attn, &arm_attn)
        {
            for frob in [
                proj_frob_state_matrix_delta(&c_a.w_q_proj, &a_a.w_q_proj, &q_attn)?,
                proj_frob_state_matrix_delta(&c_a.w_k_proj, &a_a.w_k_proj, &q_attn)?,
                proj_frob_state_matrix_delta(&c_a.w_v_proj, &a_a.w_v_proj, &q_attn)?,
            ] {
                if frob > max_protected_proj_frob {
                    max_protected_proj_frob = frob;
                }
            }
            let o_cols = c_a.num_q_heads * c_a.head_dim;
            let q_o = orthonormal_basis_from_vectors(&pos0_o_in_vecs, o_cols)?;
            let o_frob = proj_frob_state_matrix_delta(&c_a.w_o_proj, &a_a.w_o_proj, &q_o)?;
            if o_frob > max_protected_proj_frob {
                max_protected_proj_frob = o_frob;
            }
        }

        let q_act = orthonormal_basis_from_vectors(&pos0_mlp_act_vecs, m_max)?;
        let down_frob = proj_frob_w_down_cols_delta(
            &ctrl_mlp.w_down_cols,
            &arm_mlp.w_down_cols,
            ctrl_cfg.d_model,
            &q_act,
        )?;
        if down_frob > max_protected_proj_frob {
            max_protected_proj_frob = down_frob;
        }
    }

    let (_, ctrl_norm_raw) =
        load_exact_safetensor_f64(ctrl_dir, &ctrl_layout.final_norm_tensor_key)?;
    let (_, arm_norm_raw) = load_exact_safetensor_f64(arm_dir, &arm_layout.final_norm_tensor_key)?;
    ensure_finite_slice(&ctrl_norm_raw, "ctrl final_norm")?;
    ensure_finite_slice(&arm_norm_raw, "arm final_norm")?;
    let ctrl_final_scale = effective_rmsnorm_scale(ctrl_cfg.rmsnorm_convention, &ctrl_norm_raw);
    let arm_final_scale = effective_rmsnorm_scale(arm_cfg.rmsnorm_convention, &arm_norm_raw);
    ensure_finite_slice(&ctrl_final_scale, "ctrl effective_final_scale")?;
    ensure_finite_slice(&arm_final_scale, "arm effective_final_scale")?;

    let total_positions: usize = prefixes.iter().map(Vec::len).sum();
    let mut ctrl_final_states = Vec::with_capacity(total_positions);
    let mut arm_final_states = Vec::with_capacity(total_positions);
    let mut pos_is_zero = Vec::with_capacity(total_positions);
    let mut pos0_final_norm_vecs = Vec::with_capacity(prefixes.len());

    for p in 0..prefixes.len() {
        for pos in 0..prefixes[p].len() {
            let cf =
                rms_norm_bf16_vec(&x0_seqs[p][pos], &ctrl_final_scale, ctrl_cfg.rms_norm_eps)?;
            let af = rms_norm_bf16_vec(&x1_seqs[p][pos], &arm_final_scale, arm_cfg.rms_norm_eps)?;
            if pos == 0 {
                pos0_final_norm_vecs.push(cf.clone());
            }
            ctrl_final_states.push(cf);
            arm_final_states.push(af);
            pos_is_zero.push(pos == 0);
        }
    }

    let q_final = orthonormal_basis_from_vectors(&pos0_final_norm_vecs, ctrl_cfg.d_model)?;
    let mut ctrl_best = vec![(f64::NEG_INFINITY, 0usize); total_positions];
    let mut arm_best = vec![(f64::NEG_INFINITY, 0usize); total_positions];
    let mut pos_max_diff = vec![0.0_f64; total_positions];
    let mut pos_bit_identical = vec![true; total_positions];
    let mut ctrl_pos_hashers: Vec<Sha256> = (0..total_positions).map(|_| Sha256::new()).collect();
    let mut arm_pos_hashers: Vec<Sha256> = (0..total_positions).map(|_| Sha256::new()).collect();

    let (vocab_rows, d_u) =
        inspect_exact_safetensor_matrix_2d_shape(ctrl_dir, &ctrl_layout.output_head_tensor_key)?;
    let (arm_vocab_rows, arm_d_u) =
        inspect_exact_safetensor_matrix_2d_shape(arm_dir, &arm_layout.output_head_tensor_key)?;
    if vocab_rows == 0 || vocab_rows != arm_vocab_rows || d_u != arm_d_u || d_u != ctrl_cfg.d_model
    {
        bail!(
            "output head shape mismatch or empty vocab between control ({vocab_rows}, {d_u}) and arm {arm_name} ({arm_vocab_rows}, {arm_d_u}) at d_model={}",
            ctrl_cfg.d_model
        );
    }

    let mut wu_proj_sq = 0.0_f64;
    let mut row_cursor = 0usize;
    ensure!(
        effective_vocab_size > 0 && effective_vocab_size <= vocab_rows,
        "effective vocabulary ({effective_vocab_size}) exceeds the output head ({vocab_rows}) or is empty"
    );
    while row_cursor < effective_vocab_size {
        let take = WU_STREAM_CHUNK_ROWS.min(effective_vocab_size - row_cursor);
        let row_ids: Vec<usize> = (row_cursor..row_cursor + take).collect();
        let ctrl_chunk = load_exact_selective_bf16_rows(
            ctrl_dir,
            &ctrl_layout.output_head_tensor_key,
            &row_ids,
        )?;
        let arm_chunk =
            load_exact_selective_bf16_rows(arm_dir, &arm_layout.output_head_tensor_key, &row_ids)?;

        for &v_id in &row_ids {
            let c_row = &ctrl_chunk[&v_id];
            let a_row = &arm_chunk[&v_id];
            ensure_finite_slice(c_row, "ctrl output_head row")?;
            ensure_finite_slice(a_row, "arm output_head row")?;
            if !q_final.is_empty() && c_row != a_row {
                let diff_row: Vec<f64> = a_row
                    .iter()
                    .zip(c_row.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                ensure_finite_slice(&diff_row, "output_head diff_row")?;
                for q in &q_final {
                    let d = dot_f64(&diff_row, q);
                    ensure!(
                        d.is_finite(),
                        "non-finite output_head protected projection dot ({d}) at vocab {v_id}"
                    );
                    wu_proj_sq += d * d;
                }
            }
            for idx in 0..total_positions {
                let lc_raw = dot_f64(c_row, &ctrl_final_states[idx]);
                let la_raw = dot_f64(a_row, &arm_final_states[idx]);
                ensure!(
                    lc_raw.is_finite() && la_raw.is_finite(),
                    "non-finite pre-bf16 logit at vocab {v_id}, pos {idx} (ctrl={lc_raw}, arm={la_raw})"
                );
                let lc_bf16 = bf16::from_f64(lc_raw);
                let la_bf16 = bf16::from_f64(la_raw);
                let lc = lc_bf16.to_f64();
                let la = la_bf16.to_f64();
                ensure!(
                    lc.is_finite() && la.is_finite(),
                    "non-finite bf16 logit at vocab {v_id}, pos {idx} (ctrl={lc}, arm={la})"
                );
                let diff = (la - lc).abs();
                ensure!(
                    diff.is_finite(),
                    "non-finite bf16 logit diff ({diff}) at vocab {v_id}, pos {idx}"
                );
                let lc_bytes = lc_bf16.to_le_bytes();
                let la_bytes = la_bf16.to_le_bytes();
                ctrl_pos_hashers[idx].update(lc_bytes);
                arm_pos_hashers[idx].update(la_bytes);
                if lc_bytes != la_bytes || diff != 0.0 {
                    pos_bit_identical[idx] = false;
                }
                if lc > ctrl_best[idx].0 {
                    ctrl_best[idx] = (lc, v_id);
                }
                if la > arm_best[idx].0 {
                    arm_best[idx] = (la, v_id);
                }
                if diff > pos_max_diff[idx] {
                    pos_max_diff[idx] = diff;
                }
            }
        }
        row_cursor += take;
    }
    let wu_frob = wu_proj_sq.sqrt();
    ensure!(
        wu_frob.is_finite(),
        "non-finite output_head protected projection Frobenius norm ({wu_frob})"
    );
    if wu_frob > max_protected_proj_frob {
        max_protected_proj_frob = wu_frob;
    }

    let ctrl_pos_digests: Vec<[u8; 32]> = ctrl_pos_hashers
        .into_iter()
        .map(|h| h.finalize().into())
        .collect();
    let arm_pos_digests: Vec<[u8; 32]> = arm_pos_hashers
        .into_iter()
        .map(|h| h.finalize().into())
        .collect();

    let mut max_abs_logit_diff_vs_control = 0.0_f64;
    for (idx, &d) in pos_max_diff.iter().enumerate() {
        ensure!(
            d.is_finite() && ctrl_best[idx].0.is_finite() && arm_best[idx].0.is_finite(),
            "non-finite best logit or max diff at position {idx}"
        );
        if d > max_abs_logit_diff_vs_control {
            max_abs_logit_diff_vs_control = d;
        }
    }
    let argmax_matches = (0..total_positions)
        .filter(|&idx| ctrl_best[idx].1 == arm_best[idx].1)
        .count();
    let argmax_match_fraction = if total_positions > 0 {
        (argmax_matches as f64) / (total_positions as f64)
    } else {
        1.0
    };

    let pos0_total = pos_is_zero.iter().filter(|&&z| z).count();
    let pos0_exact_zeros = (0..total_positions)
        .filter(|&idx| {
            pos_is_zero[idx]
                && pos_max_diff[idx] == 0.0
                && pos_bit_identical[idx]
                && ctrl_pos_digests[idx] == arm_pos_digests[idx]
        })
        .count();
    let pos0_tol_1e5_matches = (0..total_positions)
        .filter(|&idx| pos_is_zero[idx] && pos_max_diff[idx] <= POS0_TOL_1E5)
        .count();
    let pos0_exact_zero_fraction = if pos0_total > 0 {
        (pos0_exact_zeros as f64) / (pos0_total as f64)
    } else {
        1.0
    };
    let pos0_tol_1e5_fraction = if pos0_total > 0 {
        (pos0_tol_1e5_matches as f64) / (pos0_total as f64)
    } else {
        1.0
    };

    let mut pos_cursor = 0usize;
    let mut exact_prefix_sha_matches = 0usize;
    for p_seq in prefixes {
        let end = pos_cursor + p_seq.len();
        let mut p_ctrl_h = Sha256::new();
        let mut p_arm_h = Sha256::new();
        let mut all_pos_exact = true;
        for idx in pos_cursor..end {
            p_ctrl_h.update(ctrl_pos_digests[idx]);
            p_arm_h.update(arm_pos_digests[idx]);
            if pos_max_diff[idx] != 0.0 || !pos_bit_identical[idx] {
                all_pos_exact = false;
            }
        }
        if all_pos_exact && p_ctrl_h.finalize() == p_arm_h.finalize() {
            exact_prefix_sha_matches += 1;
        }
        pos_cursor = end;
    }
    let exact_logits_sha256_match_fraction = if !prefixes.is_empty() {
        (exact_prefix_sha_matches as f64) / (prefixes.len() as f64)
    } else {
        1.0
    };
    let bit_identical_all_positions = max_abs_logit_diff_vs_control == 0.0
        && pos_bit_identical.iter().all(|&b| b)
        && exact_prefix_sha_matches == prefixes.len();

    ensure!(
        max_abs_logit_diff_vs_control.is_finite()
            && argmax_match_fraction.is_finite()
            && pos0_exact_zero_fraction.is_finite()
            && pos0_tol_1e5_fraction.is_finite()
            && max_protected_proj_frob.is_finite()
            && restored_input_direct_delta_l2.is_finite()
            && upstream_drift_mediated_l2.is_finite()
            && exact_logits_sha256_match_fraction.is_finite(),
        "non-finite scalar in PhysicalArmEval for {arm_name}"
    );

    Ok(PhysicalArmEval {
        receipt: Bf16PhysicalGateArmReceipt {
            arm_name: arm_name.to_owned(),
            max_abs_logit_diff_vs_control,
            argmax_match_fraction,
            pos0_exact_zero_fraction,
            pos0_tol_1e5_fraction,
            exact_logits_sha256_match_fraction,
            max_protected_proj_frob,
            restored_input_direct_delta_l2,
            upstream_drift_mediated_l2,
            bit_identical_all_positions,
            tolerance_gate_holds: false,
        },
        exact_logits_sha256_match_fraction,
    })
}

pub(super) fn run_bf16_physical_gate_with_sha_fraction(
    stock_dir: &Path,
    zero_widen_dir: &Path,
    active_dir: &Path,
    sham_dir: Option<&Path>,
) -> Result<PhysicalGateWithSha> {
    verify_optional_export_receipt(stock_dir, None)?;
    verify_optional_export_receipt(zero_widen_dir, Some("zero_widen"))?;
    let active_receipt = verify_optional_export_receipt(active_dir, None)?;
    if let Some(sd) = sham_dir {
        verify_optional_export_receipt(sd, None)?;
    }

    let stock_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(stock_dir)?;
    let stock_layout = resolve_checkpoint_layout(stock_dir, &stock_cfg)?;
    let (vocab_rows, _) =
        inspect_exact_safetensor_matrix_2d_shape(stock_dir, &stock_layout.embed_tensor_key)?;
    ensure!(vocab_rows > 0, "stock checkpoint embedding table has 0 rows");
    let tokenizer = portia_arch::model_identity::EffectiveTokenizer::read(stock_dir)?;
    for dir in [Some(zero_widen_dir), Some(active_dir), sham_dir]
        .into_iter()
        .flatten()
    {
        if dir != stock_dir {
            ensure!(
                tokenizer == portia_arch::model_identity::EffectiveTokenizer::read(dir)?,
                "checkpoint {} has a different effective tokenizer from stock",
                dir.display()
            );
        }
    }
    let stops = portia_arch::model_identity::ResolvedStopProfile::resolve(
        &tokenizer,
        Some(stock_dir),
        None,
        None,
        portia_arch::model_identity::RoleBoundaryRequirement::StopTokensOnly,
    )?;
    let effective_vocab_size = stops.effective_vocab_size();
    ensure!(
        effective_vocab_size <= vocab_rows,
        "effective vocabulary ({effective_vocab_size}) exceeds stock embedding rows ({vocab_rows})"
    );
    let prefixes: Vec<Vec<usize>> = static_silent_background_prefixes(&stops)?
        .into_iter()
        .map(|row| row.into_iter().map(|id| id as usize).collect())
        .collect();

    let zw_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(zero_widen_dir)?;
    let zw_layout = resolve_checkpoint_layout(zero_widen_dir, &zw_cfg)?;

    let zw_eval = eval_bf16_arm(
        "zero_widen_vs_stock",
        stock_dir,
        &stock_cfg,
        &stock_layout,
        zero_widen_dir,
        effective_vocab_size,
        &prefixes,
    )?;
    let active_eval = eval_bf16_arm(
        "active_vs_zero_widen",
        zero_widen_dir,
        &zw_cfg,
        &zw_layout,
        active_dir,
        effective_vocab_size,
        &prefixes,
    )?;
    let mut sham_vs_zero_widen = match sham_dir {
        Some(sd) => Some(
            eval_bf16_arm(
                "sham_vs_zero_widen",
                zero_widen_dir,
                &zw_cfg,
                &zw_layout,
                sd,
                effective_vocab_size,
                &prefixes,
            )?
            .receipt,
        ),
        None => None,
    };

    let mut zero_widen_vs_stock = zw_eval.receipt;
    let mut active_vs_zero_widen = active_eval.receipt;

    let zw_ok = zero_widen_vs_stock.max_abs_logit_diff_vs_control <= ZERO_WIDEN_MAX_LOGIT_TOL
        && (zero_widen_vs_stock.argmax_match_fraction - 1.0).abs() <= 1e-12
        && (zero_widen_vs_stock.pos0_tol_1e5_fraction - 1.0).abs() <= 1e-12
        && zero_widen_vs_stock.max_protected_proj_frob <= ZERO_WIDEN_MAX_LOGIT_TOL;
    zero_widen_vs_stock.tolerance_gate_holds = zw_ok;

    let active_ok = active_vs_zero_widen.max_abs_logit_diff_vs_control <= ACTIVE_SILENT_MAX_LOGIT_TOL
        && active_vs_zero_widen.argmax_match_fraction >= 0.99
        && (active_vs_zero_widen.pos0_tol_1e5_fraction - 1.0).abs() <= 1e-12
        && active_vs_zero_widen.max_protected_proj_frob <= PROTECTED_PROJ_FROB_TOL;
    active_vs_zero_widen.tolerance_gate_holds = active_ok;

    let sham_ok = match sham_vs_zero_widen.as_mut() {
        Some(s) => {
            let ok = s.pos0_tol_1e5_fraction >= 1.0 - 1e-12
                && s.max_protected_proj_frob <= PROTECTED_PROJ_FROB_TOL;
            s.tolerance_gate_holds = ok;
            ok
        }
        None => true,
    };

    let tolerance_gate_holds = zw_ok && active_ok && sham_ok;
    let bit_identical_all_positions = zero_widen_vs_stock.bit_identical_all_positions
        && active_vs_zero_widen.bit_identical_all_positions
        && sham_vs_zero_widen
            .as_ref()
            .is_none_or(|s| s.bit_identical_all_positions);

    Ok(PhysicalGateWithSha {
        emitted_banks: active_receipt.map(|receipt| receipt.emitted_banks),
        report: Bf16PhysicalGateReport {
            prefixes_checked: prefixes.len(),
            zero_widen_vs_stock,
            active_vs_zero_widen,
            sham_vs_zero_widen,
            bit_identical_all_positions,
            tolerance_gate_holds,
            gate_holds: tolerance_gate_holds,
        },
        exact_logits_sha256_match_fraction: active_eval
            .exact_logits_sha256_match_fraction
            .min(zw_eval.exact_logits_sha256_match_fraction),
        exported_vs_mounted_max_abs_logit_diff: None,
        exported_vs_mounted_bit_identical: true,
    })
}

pub fn run_bf16_physical_gate(
    stock_dir: &Path,
    zero_widen_dir: &Path,
    active_dir: &Path,
    sham_dir: Option<&Path>,
) -> Result<Bf16PhysicalGateReport> {
    run_bf16_physical_gate_with_sha_fraction(stock_dir, zero_widen_dir, active_dir, sham_dir)
        .map(|res| res.report)
}
