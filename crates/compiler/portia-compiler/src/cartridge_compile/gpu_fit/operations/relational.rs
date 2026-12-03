//! Replay held-out NoPE edges at their GQA receiver, with the complete co-mounted BF16 slot set.
use super::{operands::Array, FitKernel, FitReceiver, FitStage, PlannedKernel, PreparedFit};
use crate::{
    numerics::{
        dot_f64, eval::gqa::load_qwen_gqa_eval_block, l2_norm,
        qwen_config::QwenCheckpointConfig, rms_norm_slice,
        safetensors_io::{self, QwenAttentionLayerWeights},
    },
    solvers::mlp::actuation::NativeMlpProjection,
};
use crate::wire::fitting::CompilationMode;
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{ensure, Context, Result};
use faer::Mat;
use portia_core::{ComputeDtype, MountPolicy, WireBankKey};
use safetensors::SafeTensors;
use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, path::Path};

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

fn resident_weight(v: f64, dtype: ComputeDtype) -> f64 {
    match dtype {
        ComputeDtype::Bfloat16 => half::bf16::from_f64(v).to_f64(),
        ComputeDtype::Float16 => half::f16::from_f64(v).to_f64(),
        ComputeDtype::Float32 => f64::from(v as f32),
    }
}

fn resident_row(row: &[f64], dtype: ComputeDtype) -> Cow<'_, [f64]> {
    if row.iter().all(|&v| resident_weight(v, dtype) == v) {
        Cow::Borrowed(row)
    } else {
        Cow::Owned(row.iter().map(|&v| resident_weight(v, dtype)).collect())
    }
}

// Match the fitter's rank calculation: normalize each constraint block separately before
// joining its row space. The original (un-normalized) rows still govern leakage.
fn constraint_nullity(blocks: [&[&[f64]]; 3], width: usize) -> Result<usize> {
    let mut basis = Vec::new();
    for rows in blocks.into_iter().filter(|rows| !rows.is_empty()) {
        ensure!(
            rows.iter().all(|row| row.len() == width && row.iter().all(|v| v.is_finite())),
            "invalid relational constraint rows"
        );
        let svd = Mat::<f64>::from_fn(rows.len(), width, |r, c| rows[r][c])
            .thin_svd().map_err(|e| anyhow::anyhow!("relational constraint SVD failed: {e:?}"))?;
        let spectrum = svd.S().column_vector();
        let cutoff = 1e-10 * spectrum[0].max(1.0);
        for k in (0..spectrum.nrows()).take_while(|&k| spectrum[k] > cutoff) {
            basis.push((0..width).map(|i| svd.V()[(i, k)]).collect::<Vec<_>>());
        }
    }
    if basis.is_empty() {
        return Ok(width);
    }
    let svd = Mat::<f64>::from_fn(basis.len(), width, |r, c| basis[r][c])
        .thin_svd().map_err(|e| anyhow::anyhow!("joined relational constraint SVD failed: {e:?}"))?;
    let spectrum = svd.S().column_vector();
    let cutoff = 1e-9 * spectrum[0];
    let rank = (0..spectrum.nrows()).take_while(|&k| spectrum[k] > cutoff).count();
    Ok(width - rank)
}

const MAX_ON_WRITE_RATIO: f64 = 0.18;

struct BridgeMount<'a> {
    on: Vec<&'a WireSlotEntryJson>,
    off: Vec<&'a WireSlotEntryJson>,
}

impl<'a> BridgeMount<'a> {
    fn new(mut on: Vec<&'a WireSlotEntryJson>, bridge_intervals: &BTreeSet<(usize, usize)>) -> Result<Self> {
        on.sort_by_key(|entry| entry.slot_lo);
        ensure!(
            on.windows(2).all(|entries| entries[0].slot_hi <= entries[1].slot_lo),
            "physically co-mounted relational intervals overlap"
        );
        let off = on.iter().copied()
            .filter(|entry| !bridge_intervals.contains(&(entry.slot_lo, entry.slot_hi)))
            .collect::<Vec<_>>();
        ensure!(on.len() - off.len() == bridge_intervals.len(), "missing mounted relational interval");
        Ok(Self { on, off })
    }

    fn on_write_ratio(&self, native: &NativeMlpProjection<'_>, x: &[f64], raw: &[f64]) -> Result<f64> {
        ensure!(x.len() == raw.len() && x.iter().chain(raw).all(|v| v.is_finite()),
            "invalid relational pre-MLP input or raw GQA residual");
        let denominator = l2_norm(raw);
        let row = native.row(x)?;
        // Both arms use the same stock accumulator and keep every non-bridge interval.
        // Subtraction takes place after the native down projection rounds both outputs.
        let on = row.delta(self.on.iter().copied())?;
        let off = row.delta(self.off.iter().copied())?;
        let increment: Vec<_> = on.into_iter().zip(off).map(|(a, b)| a - b).collect();
        let numerator = l2_norm(&increment);
        ensure!(denominator.is_finite() && numerator.is_finite(), "nonfinite relational ON write");
        if denominator == 0. && numerator == 0. {
            return Ok(0.);
        }
        ensure!(
            numerator <= MAX_ON_WRITE_RATIO * denominator,
            "relational ON write exceeds {MAX_ON_WRITE_RATIO} of the registered raw GQA residual: {numerator} / {denominator}"
        );
        Ok(numerator / denominator)
    }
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
            && copy_heads.iter().all(|&h| h < block.num_q_heads)
            && copy_heads.iter().collect::<BTreeSet<_>>().len() == copy_heads.len(),
        "NoPE topology/head assignment differs from checkpoint"
    );
    let mut key_mount = None;
    let mut query_mount = None;
    let mut owned_intervals = BTreeSet::new();
    for r in &k.receivers {
        let (mount, lo, hi) = &prepared.allocated[r.leaf()];
        let m = mount.policy();
        owned_intervals.insert((m, manifest.base_intermediate_size + lo, manifest.base_intermediate_size + hi));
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
    // Static receivers also coexist with any active dynamic bank. Such contexts must be named.
    if !manifest.banks.is_empty() {
        ensure!(
            key_mount != Some(MountPolicy::PermanentStatic)
                && query_mount != Some(MountPolicy::PermanentStatic),
            "static/dynamic relational verification requires explicit mounted bank context"
        );
    }
    let mount_at = |policy: MountPolicy| {
        let owned = owned_intervals.iter()
            .filter(|(mount, _, _)| mount.co_mounted_with(policy))
            .map(|&(_, lo, hi)| (lo, hi)).collect();
        BridgeMount::new(comounted(manifest, policy, s.layer), &owned)
    };
    let key = mount_at(key_mount.context("no physical key")?)?;
    let query = mount_at(query_mount.context("no physical query")?)?;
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
    // The numerical fitter loads its parameters into request compute precision
    // before extracting the blocks. Qwen's effective RMSNorm gain is FP32.
    let dtype = prepared.request.checkpoint.compatibility.compute_dtype();
    let norm = block.rmsnorm_convention;
    let gain: Vec<_> = block.input_norm_scale.iter().map(|&v| {
        let raw = resident_weight(norm.raw_from_effective_gain(v), dtype);
        f64::from(norm.effective_gain(raw) as f32)
    }).collect();
    let scaled = |row: &[f64]| -> Vec<f64> {
        row.iter().zip(&gain).map(|(u, g)| u * g).collect()
    };
    let values: Vec<_> = (0..block.w_v_proj.nrows())
        .map(|i| resident_row(block.w_v_proj.row(i), dtype)).collect();
    let values: Vec<_> = values.iter().map(Cow::as_ref).collect();
    let gate_weights: Vec<_> = (0..block.num_q_heads).filter_map(|h| {
        let offset = block.query_layout.head_gate_row_offset(h, block.head_dim)?;
        Some((offset..offset + block.head_dim)
            .map(|i| resident_row(block.w_q_proj.row(i), dtype)).collect::<Vec<_>>())
    }).collect();
    let gates: Vec<_> = gate_weights.iter()
        .map(|rows| rows.iter().map(Cow::as_ref).collect::<Vec<_>>()).collect();
    let all_gates: Vec<_> = gates.iter().flatten().copied().collect();
    let scaled_values: Vec<_> = values.iter().map(|row| scaled(row)).collect();
    let scaled_values: Vec<_> = scaled_values.iter().map(Vec::as_slice).collect();
    let scaled_gates: Vec<_> = all_gates.iter().map(|row| scaled(row)).collect();
    let scaled_gates: Vec<_> = scaled_gates.iter().map(Vec::as_slice).collect();
    let required = 2 * rank;
    let full_nullity = constraint_nullity([&scaled_values, &scaled_gates, &forb], block.hidden_dim)?;
    let mut protected_gates = all_gates;
    let mut off_head_gates = Vec::new();
    if full_nullity < required {
        ensure!(
            !gates.is_empty() && copy_heads.len() < block.num_q_heads,
            "relational full protection nullspace {full_nullity} cannot supply {required} carrier directions"
        );
        protected_gates.clear();
        for (h, rows) in gates.iter().enumerate() {
            if copy_heads.contains(&h) {
                protected_gates.extend(rows.iter().copied());
            } else {
                off_head_gates.extend(rows.iter().copied());
            }
        }
        let protected_indices: Vec<_> = copy_heads.iter()
            .flat_map(|&h| h * block.head_dim..(h + 1) * block.head_dim).collect();
        let active_scaled: Vec<_> = protected_indices.iter().map(|&i| scaled_gates[i]).collect();
        let nullity = constraint_nullity([&scaled_values, &active_scaled, &forb], block.hidden_dim)?;
        ensure!(nullity >= required,
            "relational declared-head protection nullspace {nullity} cannot supply {required} carrier directions");
    }
    report.insert("full_gate_nullity".into(), full_nullity as f64);
    let mut max_leak: f64 = 0.;
    let mut max_off_head_gate_bf16: f64 = 0.;
    let mut fp32_leaks = [0.; 4];
    let key_down = super::publish::rows(coefficients, &s.outputs["key_down"], required, block.hidden_dim)?;
    let query_down = super::publish::rows(coefficients, &s.outputs["query_down"], required, block.hidden_dim)?;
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
        let (down, channel) = match r {
            FitReceiver::Key { channel, .. } => (&key_down, *channel),
            FitReceiver::Query { channel, .. } => (&query_down, *channel),
            _ => anyhow::bail!("relational endpoint changed"),
        };
        for row in &down[2 * channel..2 * channel + 2] {
            let column: Vec<_> = row.iter().map(|&v| f64::from(v)).collect();
            let scaled = scaled(&column);
            for (max, leak) in fp32_leaks.iter_mut().zip([
                projection_leak(&values, &scaled),
                projection_leak(&protected_gates, &scaled),
                projection_leak(&forb, &column),
                projection_leak(&off_head_gates, &scaled),
            ]) {
                ensure!(leak.is_finite(), "nonfinite relational projection leak");
                *max = f64::max(*max, leak);
            }
        }
    }
    // BF16 roundoff can rotate a unit column by a few ulps. The executable must remain submerged.
    ensure!(max_leak<=0.008,"post-BF16 relational direction leaks into V, query-output gate or forbidden geometry: {max_leak}");
    report.insert("max_protected_cosine_bf16".into(), max_leak);
    let [value, gate, forbidden, off_head] = fp32_leaks;
    ensure!(
        value.max(gate).max(forbidden) < 1e-5,
        "relational direction exceeds FP32 protection: V={value:.3e}, protected Q gate={gate:.3e}, forbidden={forbidden:.3e}"
    );
    report.extend([
        ("wv_leak_max".into(), value),
        ("q_gate_leak_max".into(), gate),
        ("forb_leak_max".into(), forbidden),
    ]);
    if !off_head_gates.is_empty() {
        report.extend([
            ("q_gate_off_head_leak_max".into(), off_head),
            ("max_off_head_gate_cosine_bf16".into(), max_off_head_gate_bf16),
        ]);
    }

    let config = QwenCheckpointConfig::from_checkpoint_dir(checkpoint)?;
    let layout = safetensors_io::resolve_checkpoint_layout(checkpoint, &config)?;
    let native = safetensors_io::load_downstream_swiglu_block_with_convention(
        checkpoint, &layout.layer_prefix, s.layer.get(), config.rmsnorm_convention
    )?;
    ensure!(native.intermediate_size == manifest.base_intermediate_size,
        "relational ON write cannot reconstruct the installed base MLP width");
    let native = NativeMlpProjection::from_edits(&native, &manifest.native_slot_replacements)?;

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
        let mut ratios = Vec::new();
        for &i in positive {
            let row=observations.iter().find(|r|r.row==i).context("relational edge lacks physical-world provenance")?;
            let (margins,count)=worlds.entry(row.world_id.as_str()).or_default();
            *count+=1;
            ensure!(i < key_states.len(), "physical pair selector out of range");
            let lo = offsets[i] as usize;
            let hi = offsets[i + 1] as usize;
            let checked = |mount: &BridgeMount<'_>, x, raw, arm| {
                mount.on_write_ratio(&native, x, raw)
                    .with_context(|| format!("{name} world {} edge {i} ({arm})", row.world_id))
            };
            ratios.push(checked(&key, key_states[i], key_res[i], "key")?);
            ratios.push(checked(&query, query_states[i], query_res[i], "query")?);
            for j in lo..hi {
                ratios.push(checked(&key, decoys[j], decoy_res[j], "decoy")?);
            }
            for (patched, sum) in margins.iter_mut().enumerate() {
                let rk = if patched == 0 {
                    key_res[i].to_vec()
                } else {
                    apply(&key.on, key_states[i], key_res[i])?
                };
                let rq = if patched == 0 {
                    query_res[i].to_vec()
                } else {
                    apply(&query.on, query_states[i], query_res[i])?
                };
                for &head in copy_heads {
                    let q = project(&block, &rq, head, true)?;
                    let matched = dot_f64(&q, &project(&block, &rk, head, false)?);
                    let mut wrong = 0.;
                    for j in lo..hi {
                        let rd = if patched == 0 {
                            decoy_res[j].to_vec()
                        } else {
                            apply(&key.on, decoys[j], decoy_res[j])?
                        };
                        wrong += dot_f64(&q, &project(&block, &rd, head, false)?);
                    }
                    *sum += (matched - wrong / ((hi - lo) as f64))
                        / copy_heads.len() as f64;
                }
            }
        }
        ratios.sort_by(f64::total_cmp);
        let n = ratios.len();
        let median = (ratios[(n - 1) / 2] + ratios[n / 2]) / 2.;
        report.insert(format!("{name}_median_on_write_ratio_bf16"), median);
        report.insert(format!("{name}_max_on_write_ratio_bf16"), ratios[n - 1]);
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
        for (entries, off) in [(&key.on, &off_key), (&query.on, &off_query)] {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{discovery::DownstreamSwigluBlock, numerics::StateMatrix, wire::WireNativeMlpReplaceSpecJson};

    #[test]
    fn measured_relational_nullity_ignores_duplicate_rows_and_includes_forbidden_space() -> Result<()> {
        let v = [1., 0., 0., 0.];
        let q = [0., 1., 0., 0.];
        let off = [0., 0., 1., 0.];
        let forb = [0., 0., 0., 1.];
        let values: &[&[f64]] = &[&v, &v, &v];
        // Six rows for width four do not justify dropping any output gates.
        assert_eq!(constraint_nullity([values, &[&q, &q, &v], &[]], 4)?, 2);
        // The measured third row direction (or the forbidden basis alone) can
        // consume one more dimension. Only an explicit subset can free a gate.
        assert_eq!(constraint_nullity([values, &[&q, &off], &[]], 4)?, 1);
        assert_eq!(constraint_nullity([values, &[&q], &[&forb]], 4)?, 1);
        assert_eq!(constraint_nullity([values, &[&q], &[]], 4)?, 2);
        Ok(())
    }

    #[test]
    fn relational_on_cap_keeps_siblings_in_both_rounded_arms() -> Result<()> {
        let weights = StateMatrix::from_rows("test stock MLP", &[vec![0.]])?;
        let block = DownstreamSwigluBlock::try_new(
            0, vec![1.], weights.clone(), weights.clone(), weights,
        )?;
        let native = NativeMlpProjection::from_edits(&block, &[])?;
        let entry = |slot, scalar| WireSlotEntryJson {
            slot_lo: slot,
            slot_hi: slot + 1,
            w_gate: vec![vec![8.]],
            w_up: vec![vec![1.]],
            w_down: vec![vec![scalar]],
            ..Default::default()
        };
        let bridge = entry(1, 0.03125);
        let sibling = entry(2, -0.03125);
        let owned = BTreeSet::from([(1, 2)]);
        let mounted = BridgeMount::new(vec![&sibling, &bridge], &owned)?;
        // Total mounted write cancels, but muting only the bridge recovers its 0.25 effect.
        assert_eq!(native.row(&[1.])?.delta(mounted.on.iter().copied())?, vec![0.]);
        assert!(mounted.on_write_ratio(&native, &[1.], &[1.]).is_err());
        assert_eq!(mounted.on_write_ratio(&native, &[1.], &[2.])?, 0.125);

        let sibling_edits = [WireNativeMlpReplaceSpecJson {
            layer_index: 0,
            slot_indices: vec![0],
            gate_rows: vec![8.],
            up_rows: vec![1.],
            down_cols: vec![16.],
            expected_base_triplet_sha256: String::new(),
        }];
        let native = NativeMlpProjection::from_edits(&block, &sibling_edits)?;
        // At 128, the same increment disappears in rounding in both arms.
        let mounted = BridgeMount::new(vec![&bridge], &owned)?;
        assert_eq!(mounted.on_write_ratio(&native, &[1.], &[1.])?, 0.);
        Ok(())
    }
}
