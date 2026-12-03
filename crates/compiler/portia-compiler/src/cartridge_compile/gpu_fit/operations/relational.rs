//! Replay held-out NoPE edges at their GQA receiver, with the complete co-mounted BF16 slot set.
use super::{operands::Array, FitKernel, FitReceiver, FitStage, PlannedKernel, PreparedFit};
use crate::numerics::{
    dot_f64, eval::gqa::load_qwen_gqa_eval_block, rms_norm_slice,
    safetensors_io::QwenAttentionLayerWeights,
};
use crate::wire::fitting::CompilationMode;
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{ensure, Context, Result};
use portia_core::{MountPolicy, WireBankKey};
use safetensors::SafeTensors;
use std::{collections::BTreeMap, path::Path};

pub(in crate::cartridge_compile::gpu_fit) fn install(
    prepared: &PreparedFit,
    k: &PlannedKernel,
    s: &FitStage,
    output: &SafeTensors<'_>,
    manifest: &mut WireCartridgeManifestJson,
) -> Result<()> {
    let FitKernel::NopeRelationalBridge { rank, .. } = k.kernel else {
        anyhow::bail!("expected relational kernel")
    };
    let q = output.tensor(&s.outputs["query_gate"])?;
    ensure!(
        q.shape().len() == 2 && q.shape()[0] == 2 * rank,
        "{}: wrong relational rank",
        k.key
    );
    let h = q.shape()[1];
    for r in &k.receivers {
        let (side, channel) = match r {
            FitReceiver::Key { channel, .. } => ("key", *channel),
            FitReceiver::Query { channel, .. } => ("query", *channel),
            _ => anyhow::bail!("relational receiver changed"),
        };
        let (mount, lo, hi) = prepared
            .allocated
            .get(r.leaf())
            .context("missing allocated relational endpoint")?;
        let matrix = |axis: &str| -> Result<Vec<Vec<f32>>> {
            let rows =
                super::publish::rows(output, &s.outputs[&format!("{side}_{axis}")], 2 * rank, h)?;
            Ok(rows[2 * channel..2 * channel + 2].to_vec())
        };
        let entry = super::publish::slot_entry(
            prepared.base_intermediate_size,
            (*lo, *hi),
            matrix("gate")?,
            matrix("up")?,
            matrix("down")?,
        )?;
        super::publish::mount_entry(manifest, mount.policy(), s.layer, entry);
    }
    Ok(())
}

fn project(
    block: &QwenAttentionLayerWeights,
    h: &[f64],
    head: usize,
    query: bool,
) -> Result<Vec<f64>> {
    ensure!(
        h.len() == block.hidden_dim,
        "GQA physical residual width differs"
    );
    let x = rms_norm_slice(h, &block.input_norm_scale, block.rms_norm_eps);
    let (start, w, scale) = if query {
        (
            block
                .query_layout
                .head_query_row_offset(head, block.head_dim),
            &block.w_q_proj,
            &block.q_norm_scale,
        )
    } else {
        (
            head / block.kv_group_size() * block.head_dim,
            &block.w_k_proj,
            &block.k_norm_scale,
        )
    };
    let raw: Vec<_> = (start..start + block.head_dim)
        .map(|i| dot_f64(w.row(i), &x))
        .collect();
    let normalized = if let Some(g) = scale {
        rms_norm_slice(&raw, g, block.rms_norm_eps)
    } else {
        raw
    };
    Ok(normalized[block.rotary_dim..].to_vec())
}

fn apply(entries: &[&WireSlotEntryJson], x: &[f64], res: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        x.len() == res.len(),
        "relational pre-MLP and raw residual width mismatch"
    );
    let mut h = res.to_vec();
    for e in entries {
        let dh = e.eval_delta_h(x)?;
        for (v, change) in h.iter_mut().zip(dh) {
            *v += change;
        }
    }
    Ok(h)
}

pub(super) fn comounted(
    manifest: &WireCartridgeManifestJson,
    policy: MountPolicy,
    layer: portia_core::LayerIndex,
) -> Vec<&WireSlotEntryJson> {
    let mut entries: Vec<_> = manifest
        .permanent_static
        .get(&layer)
        .into_iter()
        .flatten()
        .collect();
    if let MountPolicy::DynamicBank(bank) = policy {
        entries.extend(
            manifest
                .banks
                .get(&WireBankKey(bank))
                .and_then(|m| m.get(&layer))
                .into_iter()
                .flatten(),
        );
    }
    entries
}

fn projection_leak(rows: &[&[f64]], direction: &[f64]) -> f64 {
    rows.iter()
        .map(|row| dot_f64(row, direction).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn max_projection_cosine(rows: &[&[f64]], direction: &[f64]) -> f64 {
    let norm = dot_f64(direction, direction).sqrt();
    rows.iter()
        .filter_map(|row| {
            let scale = dot_f64(row, row).sqrt() * norm;
            (scale > 0.).then(|| dot_f64(row, direction).abs() / scale)
        })
        .fold(0., f64::max)
}

pub(in crate::cartridge_compile::gpu_fit) fn verify(
    prepared: &PreparedFit,
    k: &PlannedKernel,
    s: &FitStage,
    inputs: &BTreeMap<String, Array>,
    coefficients: &SafeTensors<'_>,
    manifest: &WireCartridgeManifestJson,
    checkpoint: &Path,
) -> Result<BTreeMap<String, f64>> {
    let FitKernel::NopeRelationalBridge {
        gqa_layer,
        copy_heads,
        rank,
    } = &k.kernel
    else {
        anyhow::bail!("expected relational kernel")
    };
    let block = load_qwen_gqa_eval_block(checkpoint, gqa_layer.get(), None)?.attn;
    ensure!(
        block.rotary_dim > 0
            && block.rotary_dim < block.head_dim
            && !copy_heads.is_empty()
            && copy_heads.iter().all(|&h| h < block.num_q_heads),
        "NoPE topology/head assignment differs from checkpoint"
    );
    let mut key_mount = None;
    let mut query_mount = None;
    for r in &k.receivers {
        let m = prepared.allocated[r.leaf()].0.policy();
        let dst = if matches!(r, FitReceiver::Key { .. }) {
            &mut key_mount
        } else {
            &mut query_mount
        };
        ensure!(
            dst.replace(m).is_none_or(|old| old == m),
            "all channels of an input need one physical phase"
        );
    }
    let key = comounted(manifest, key_mount.context("no physical key")?, s.layer);
    let query = comounted(manifest, query_mount.context("no physical query")?, s.layer);
    // Static receivers also coexist with any active dynamic bank. Such contexts must be named.
    if !manifest.banks.is_empty() {
        ensure!(
            key_mount != Some(MountPolicy::PermanentStatic)
                && query_mount != Some(MountPolicy::PermanentStatic),
            "static/dynamic relational verification requires explicit mounted bank context"
        );
    }
    let matrix = |role: &str| inputs[&s.inputs[role]].matrix();
    let key_states = matrix("ddl_positive")?;
    let query_states = matrix("query_positive")?;
    let decoys = matrix("decoys")?;
    let key_res = matrix("ddl_residuals")?;
    let query_res = matrix("query_residuals")?;
    let decoy_res = matrix("decoy_residuals")?;
    let off_key = matrix("ddl_off")?;
    let off_query = matrix("query_off")?;
    let bg = matrix("background")?;
    let offsets = inputs[&s.inputs["decoy_offsets"]].integers()?;
    ensure!(
        key_states.len() == query_states.len()
            && key_states.len() == key_res.len()
            && query_states.len() == query_res.len()
            && decoys.len() == decoy_res.len()
            && offsets.len() == key_states.len() + 1
            && offsets.first() == Some(&0)
            && offsets.last() == Some(&(decoys.len() as i64))
            && offsets.windows(2).all(|w| w[0] < w[1]),
        "unaligned physical relational edge operands"
    );
    let mut report = BTreeMap::new();
    let forb = matrix("forbidden")?;
    ensure!(forb.iter().all(|row| row.len() == block.hidden_dim), "forbidden width differs");
    let active_gate_only = block.num_q_heads > 1
        && block.query_layout.head_gate_row_offset(0, block.head_dim).is_some()
        && copy_heads.len() == 1
        && block.num_q_heads * block.head_dim + block.w_v_proj.nrows() + 2 * rank > block.hidden_dim;
    let values: Vec<_> = (0..block.w_v_proj.nrows()).map(|i| block.w_v_proj.row(i)).collect();
    let mut protected_gates = Vec::new();
    let mut off_head_gates = Vec::new();
    for h in 0..block.num_q_heads {
        if let Some(offset) = block.query_layout.head_gate_row_offset(h, block.head_dim) {
            let gates = if active_gate_only && h != copy_heads[0] {
                &mut off_head_gates
            } else {
                &mut protected_gates
            };
            gates.extend((offset..offset + block.head_dim).map(|i| block.w_q_proj.row(i)));
        }
    }
    let scaled = |column: &[f64]| -> Vec<f64> {
        column.iter().zip(&block.input_norm_scale).map(|(u, g)| u * g).collect()
    };
    let mut max_leak: f64 = 0.;
    let mut max_off_head_gate_bf16: f64 = 0.;
    let mut fp32_leaks = [0.; 4];
    for r in &k.receivers {
        let (mount, lo, _) = &prepared.allocated[r.leaf()];
        let e = comounted(manifest, mount.policy(), s.layer)
            .into_iter()
            .find(|e| e.slot_lo == manifest.base_intermediate_size + lo)
            .context("relational slot absent")?;
        for j in 0..e.slot_span() {
            let column: Vec<_> = e
                .w_down
                .iter()
                .map(|row| half::bf16::from_f32(row[j]).to_f64())
                .collect();
            ensure!(dot_f64(&column, &column) > 0., "silent relational channel");
            let scaled = scaled(&column);
            max_leak = max_leak.max(max_projection_cosine(&values, &scaled))
                .max(max_projection_cosine(&protected_gates, &scaled))
                .max(max_projection_cosine(&forb, &column));
            max_off_head_gate_bf16 = max_off_head_gate_bf16
                .max(max_projection_cosine(&off_head_gates, &scaled));
        }
        if active_gate_only {
            let (key, channel) = match r {
                FitReceiver::Key { channel, .. } => ("key_down", *channel),
                FitReceiver::Query { channel, .. } => ("query_down", *channel),
                _ => anyhow::bail!("relational endpoint changed"),
            };
            let down = super::publish::rows(coefficients, &s.outputs[key], 2 * rank, block.hidden_dim)?;
            for row in &down[2 * channel..2 * channel + 2] {
                let column: Vec<_> = row.iter().map(|&v| f64::from(v)).collect();
                let scaled = scaled(&column);
                for (max, leak) in fp32_leaks.iter_mut().zip([
                    projection_leak(&values, &scaled),
                    projection_leak(&protected_gates, &scaled),
                    projection_leak(&forb, &column),
                    projection_leak(&off_head_gates, &scaled),
                ]) {
                    *max = f64::max(*max, leak);
                }
            }
        }
    }
    // BF16 roundoff can rotate a unit column by a few ulps. The executable must remain submerged.
    ensure!(max_leak<=0.008,"post-BF16 relational direction leaks into V, query-output gate or forbidden geometry: {max_leak}");
    report.insert("max_protected_cosine_bf16".into(), max_leak);
    if active_gate_only {
        let [value, gate, forbidden, off_head] = fp32_leaks;
        ensure!(
            value.max(gate).max(forbidden) < 1e-5,
            "relational direction exceeds FP32 protection: V={value:.3e}, active Q gate={gate:.3e}, forbidden={forbidden:.3e}"
        );
        report.extend([
            ("wv_leak_max".into(), value),
            ("q_gate_leak_max".into(), gate),
            ("forb_leak_max".into(), forbidden),
            ("q_gate_off_head_leak_max".into(), off_head),
            ("max_off_head_gate_cosine_bf16".into(), max_off_head_gate_bf16),
        ]);
    }
    for (name, positive, negative, background) in [
        (
            "fit",
            &s.selectors.fit_positive,
            &s.selectors.fit_negative,
            &s.selectors.fit_background,
        ),
        (
            "guard",
            &s.selectors.guard_positive,
            &s.selectors.guard_negative,
            &s.selectors.guard_background,
        ),
    ] {
        if positive.is_empty() {
            ensure!(
                prepared.request.compilation_mode == CompilationMode::WindTunnelRapid,
                "uninhabited physical relational guard"
            );
            continue;
        }
        let observations=&prepared.operation_rows[&k.key];
        let mut worlds=BTreeMap::<&str,([f64;2],usize)>::new();
        for &i in positive {
            let row=observations.iter().find(|r|r.row==i).context("relational edge lacks physical-world provenance")?;
            let (margins,count)=worlds.entry(row.world_id.as_str()).or_default();
            *count+=1;
            ensure!(i < key_states.len(), "physical pair selector out of range");
            for (patched, sum) in margins.iter_mut().enumerate() {
                let rk = if patched == 0 {
                    key_res[i].to_vec()
                } else {
                    apply(&key, key_states[i], key_res[i])?
                };
                let rq = if patched == 0 {
                    query_res[i].to_vec()
                } else {
                    apply(&query, query_states[i], query_res[i])?
                };
                let lo = offsets[i] as usize;
                let hi = offsets[i + 1] as usize;
                for &head in copy_heads {
                    let q = project(&block, &rq, head, true)?;
                    let matched = dot_f64(&q, &project(&block, &rk, head, false)?);
                    let mut wrong = 0.;
                    for j in lo..hi {
                        let rd = if patched == 0 {
                            decoy_res[j].to_vec()
                        } else {
                            apply(&key, decoys[j], decoy_res[j])?
                        };
                        wrong += dot_f64(&q, &project(&block, &rd, head, false)?);
                    }
                    *sum += (matched - wrong / ((hi - lo) as f64))
                        / copy_heads.len() as f64;
                }
            }
        }
        let mut margins=[0.0;2];
        let mut gains = Vec::with_capacity(worlds.len());
        for (sum, count) in worlds.values() {
            let before=sum[0]/(*count as f64);
            let after=sum[1]/(*count as f64);
            margins[0]+=before/worlds.len() as f64;
            margins[1]+=after/worlds.len() as f64;
            gains.push(after-before);
        }
        let min_gain=gains.iter().copied().reduce(f64::min).context("no physical pair")?;
        report.insert(format!("{name}_worlds"),worlds.len() as f64);
        report.insert(format!("{name}_min_world_gain"),min_gain);
        if name=="guard" {
            // The first order statistic is a one-sided prediction bound for a new exchangeable world.
            // Its finite-sample coverage is n/(n+1), even when a world has many recorded edges.
            report.insert("guard_order_statistic_nominal_coverage".into(),worlds.len() as f64/(worlds.len()+1) as f64);
            ensure!(prepared.request.compilation_mode==CompilationMode::WindTunnelRapid || min_gain>0.0, "held-out physical world(s) lost signed relational margin");
        }
        ensure!(
            margins[1] > margins[0],
            "{name}: BF16 composite relational margin did not increase: {margins:?}"
        );
        let mut max_off: f64 = 0.;
        for (entries, off) in [(&key, &off_key), (&query, &off_query)] {
            for (indices, table) in [(negative, off), (background, &bg)] {
                for &i in indices {
                    let x = table
                        .get(i)
                        .context("physical OFF selector outside measured matrix")?;
                    let delta = apply(entries, x, &vec![0.; x.len()])?;
                    max_off = max_off.max(dot_f64(&delta, &delta).sqrt());
                }
            }
        }
        ensure!(
            max_off < 0.02,
            "{name}: composite relational OFF leak {max_off}"
        );
        report.insert(format!("{name}_margin_before"), margins[0]);
        report.insert(format!("{name}_margin_after"), margins[1]);
        report.insert(format!("{name}_max_off_l2"), max_off);
    }
    Ok(report)
}
