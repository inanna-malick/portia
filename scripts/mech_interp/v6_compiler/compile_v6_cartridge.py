"""Portia v6 unified SQL cartridge compiler (`S1` transport + `S2` full-`SELECT` NoPE bridge + `S3` ablation + `S4` static fusion).

Consumes Rust's upgraded 5-organ `LoweredSqlCircuitPlan` (`--plan-source fresh` or `embedded`) and a
verified `CalibrationTrain` `.safetensors` capture bundle, executing all four v6 stations:
  1. Station S1 (`fit_laminar_transport_basis`): measures real `aux_layer -> target_layer` Jacobian transport.
  2. Station S2 (`compile_rank_r_nope_relational_bridge`): compiles an input-dependent rank-`r` `NoPE[64:256]`
     `Q <-> K` schema/FK bridge active from `SELECT ` (`pos = 0`) across both single-table and `JOIN` queries.
  3. Station S3 (`evaluate_and_prune_organ_slices`): runs leave-one-organ-out evaluation across auxiliary
     `OrientTrunk` slices (`aux_layer` ribbon wires + `Machine-1` orient receivers/eyelids) and prunes barnacles.
  4. Station S4 (`fuse_banks_into_static_manifest`): fuses dynamic per-phase banks into a `permanent_static`
     static `.safetensors`-ready manifest certified under `torch.bfloat16` bisimulation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from typing import Any, Sequence

import torch
import torch.nn as nn

SCRIPT_ROOT = Path(__file__).resolve().parents[2]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from mech_interp import CartridgeBankMounter
from mech_interp.fisher_compiler import (
    _extract_top_vocab_basis,
    compile_fisher_cartridge_from_captures,
    load_capture_bundle,
    verify_deployed_bf16_bank_guard,
)
from mech_interp.fisher_compiler.capture import require_compilable_capture
from mech_interp.model_hooks import _get_layers, _get_norm_multiplier, load_qwen_for_mech_interp
from mech_interp.sql_organs.compile_sql_cartridge import (
    _SCALE_CONFIGS,
    _report_values,
    _reserve_tag,
    add_machine_entries,
    resolve_scale_config,
    write_json,
)
from mech_interp.sql_organs.diagnostics_and_rails import (
    DYNAMIC_SLOT_CAP,
    _count_grazing,
    _sync_manifest_guard_header,
    assess_rails,
    verify_published_router,
    calibration_audit,
    freeze_plan,
    render_v5_card,
    v5_shadow,
    v5_silence,
)
from mech_interp.sql_organs.machine1_deltanet_eyelid import (
    compile_machine1_cgs2_and_cardinality_organ,
    recapture_machine1_grazing,
)
from mech_interp.sql_organs.machine2_nope_join_bus import _fit_rows, _measure_read_contrast, _read_rows, _select_read_tapes
from mech_interp.sql_organs.operational_replay import load_operational_tapes, replay_tape
from mech_interp.sql_organs.wire_templates import resolve_qwen_wire_style, result_contract, result_rows
from mech_interp.workbench.ribbon import compute_ribbon_crossfire_and_tail_margins
from worker_common.banks import validate_mlp_bundle_tensors

from .ablation import evaluate_and_prune_organ_slices
from .propagator import fit_laminar_transport_basis
from .relational_bridge import _resolve_gqa_geometry, compile_rank_r_nope_relational_bridge
from .static_fusion import _eval_bf16_mats, fuse_banks_into_static_manifest
from .types import OrganAblationReport, OrganSliceSpec, RelationalBridgeReceipt, RelationalMatchPair, SupplementalFusionRows


def build_orient_ablation_slices(
    manifest: dict[str, Any], aux_layer: int, target_layer: int, core_target_entry_count: int
) -> list[OrganSliceSpec]:
    """Identify the auxiliary router wires and the recurrent ToolObs scrub fitted before S3."""
    slices: list[OrganSliceSpec] = []
    banks = manifest["banks"]
    layer = str(aux_layer)
    for idx, entry in enumerate(banks.get("OrientTrunk", {}).get(layer, [])):
        if aux_layer == target_layer and idx < core_target_entry_count:
            continue
        span = ("OrientTrunk", layer, entry["slot_lo"], entry["slot_hi"])
        slices.append(OrganSliceSpec(f"aux_L{layer}_wire_{idx:02d}", (span,)))
    scrub = tuple(("Prefill:ToolObs", layer, entry["slot_lo"], entry["slot_hi"])
                  for entry in banks.get("Prefill:ToolObs", {}).get(layer, [])
                  if entry.get("guard_organ") == "toolobs_decay_scrub")
    if scrub:
        slices.append(OrganSliceSpec("toolobs_decay_scrub", scrub))
    return slices


@torch.no_grad()
def harvest_and_compile_full_select_relational_bridge(
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    upstream_manifest: dict[str, Any],
    *,
    target_layer: int,
    rank_r: int,
    full_select_from_pos0: bool,
    model: nn.Module,
    guard_rows: dict[str, torch.Tensor],
    tapes,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], RelationalBridgeReceipt]:
    """Harvest `up_l = gqa_l - 1` states across single-table and `JOIN` `SELECT`s and fit Station S2."""
    layers = _get_layers(model)
    gqa_layers = [li for li in range(len(layers)) if hasattr(layers[li], "self_attn")]
    gqa_l = gqa_layers[-2] if len(gqa_layers) >= 2 else gqa_layers[-1]
    if gqa_l - 1 == target_layer and len(gqa_layers) >= 3:
        gqa_l = gqa_layers[-3]
    up_l = gqa_l - 1
    d = int(layers[up_l].mlp.down_proj.weight.shape[0])
    dev = next(model.parameters()).device

    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model).double()
    forb_list: list[torch.Tensor] = [V_top] if V_top.numel() > 0 else []
    read_dn_ents = (upstream_manifest.get("banks") or {}).get("ModePayload:Read", {}).get(str(target_layer), [])
    if read_dn_ents:
        gamma_post_t = _get_norm_multiplier(layers[target_layer].post_attention_layernorm, d, dev, model=model).float().cpu()
        wg_rd = (torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in read_dn_ents], dim=0) * gamma_post_t.unsqueeze(0)).double()
        forb_list.append(wg_rd)
    # Submerge strictly inside `ker(DeltaNet[L_target].{in_proj_a, in_proj_b})` so multi-token `SELECT`/`DESCRIBE`
    # spans never perturb downstream `Machine-1` recurrent decay `alpha_t` or Householder erase `beta_t` gates:
    for li in range(up_l + 1, min(len(layers), target_layer + 1)):
        dn_blk = getattr(layers[li], "linear_attn", None)
        if dn_blk is not None:
            gamma_dn = _get_norm_multiplier(layers[li].input_layernorm, d, dev, model=model).float().cpu().double()
            for proj_nm in ("in_proj_a", "in_proj_b"):
                proj = getattr(dn_blk, proj_nm, None)
                if proj is not None and getattr(proj, "weight", None) is not None:
                    forb_list.append(proj.weight.detach().float().cpu().double() * gamma_dn.unsqueeze(0))
    v_forb = torch.cat(forb_list, dim=0) if forb_list else None

    fit, guard = _read_rows(model, upstream_manifest, up_l, tapes, full_select=full_select_from_pos0, match_columns=True)
    edge_pairs = [RelationalMatchPair(*edge) for edge in fit.edges]
    if not edge_pairs:
        raise ValueError("S2 needs fit-world disclosed DDL-to-READ column matches")
    X_ddl_off, X_qry_off = fit.ddl_off, fit.query_off
    guard_rows[f'negative_rows.Prefill:ToolObs.{up_l}'] = guard.ddl_off
    guard_rows[f'negative_rows.ModePayload:Read.{up_l}'] = guard.query_off
    background = _fit_rows(tensors, meta, up_l, 'activations')
    background = X_ddl_off if background is None else background
    X_bg = background[::max(1, len(background) // 512)][:512]
    guard_rows.setdefault(f'activations.{up_l}', torch.cat((guard.ddl, guard.query, guard.query_off)))

    bridge_rec = compile_rank_r_nope_relational_bridge(
        model,
        gqa_l,
        edge_pairs,
        X_ddl_off,
        X_qry_off,
        X_bg,
        v_forb_basis=v_forb,
        rank_r=rank_r,
    )

    # Laminar norm cap (`<= 1.8 * width_scale` mean L2 write across `SELECT` / `DDL` cursors, matching `Machine-2`):
    # prevents multi-token `SELECT` queries from inflating downstream `RMSNorm` denominators or grazing `L21/L22` diodes.
    fit_residuals = _fit_rows(tensors, meta, target_layer, 'residuals')
    r_t_med = (fit_residuals if fit_residuals is not None else fit.query).norm(dim=-1).median().item()
    width_scale = max(float((d / 1024.0) ** 0.5), r_t_med / 15.0)

    def _laminar_scale_entries(entries: Sequence[dict[str, Any]], x_on: torch.Tensor, target_l2: float) -> tuple[list[dict[str, Any]], float]:
        wg_m = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in entries], dim=0)
        wu_m = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in entries], dim=0)
        wd_m = torch.cat([torch.tensor(e["w_down"], dtype=torch.float32) for e in entries], dim=1)
        dh_on = (torch.nn.functional.silu(x_on @ wg_m.T) * (x_on @ wu_m.T)) @ wd_m.T
        cur_l2 = max(1e-6, float(dh_on.norm(dim=-1).mean().item()))
        scale = min(1.0, float(target_l2) / cur_l2)
        scaled = [
            dict(e, w_down=(torch.tensor(e["w_down"], dtype=torch.float32) * scale).tolist())
            for e in entries
        ]
        return scaled, scale

    key_entries_lam, scale_k = _laminar_scale_entries(bridge_rec.key_entries, fit.ddl, 1.8 * width_scale)
    qry_entries_lam, scale_q = _laminar_scale_entries(bridge_rec.query_entries, fit.query, 1.6 * width_scale)

    wg_q_cat = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in qry_entries_lam], dim=0)
    wg_k_cat = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in key_entries_lam], dim=0)
    guard_query_gates = guard.query_off @ wg_q_cat.T
    grazing = int(_count_grazing(guard_query_gates) + _count_grazing(guard.ddl_off @ wg_k_cat.T))
    wu_q_cat = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in qry_entries_lam])
    guard_read_activation = torch.nn.functional.silu(guard_query_gates) * (guard.query_off @ wu_q_cat.T)
    metrics = {
        "gqa_layer": int(bridge_rec.gqa_layer),
        "upstream_layer": int(bridge_rec.upstream_layer),
        "rank_r": int(bridge_rec.rank_r),
        "full_select_span_from_pos0": bool(full_select_from_pos0),
        "copy_heads": list(bridge_rec.copy_heads),
        "laminar_scale_key": round(scale_k, 4),
        "laminar_scale_query": round(scale_q, 4),
        "wv_linear_leakage_max": round(float(bridge_rec.wv_leak_max), 7),
        "forb_leakage_max": round(float(bridge_rec.forb_leak_max), 7),
        "off_target_read_act_max": float(guard_read_activation.abs().max()),
        "fit_contrast": _measure_read_contrast(fit, key_entries_lam, qry_entries_lam),
        "guard_contrast": _measure_read_contrast(guard, key_entries_lam, qry_entries_lam),
        "fit_worlds": sorted(fit.worlds),
        "guard_worlds": sorted(guard.worlds),
        "fit_column_matches": len(edge_pairs),
        "guard_column_matches": len(guard.edges),
        "off_target_boundary_grazing_count": grazing,
        "matched_vs_decoy_scope": "fit objective before laminar scaling",
        "mean_matched_vs_decoy_margin_before": round(float(bridge_rec.mean_matched_vs_decoy_margin_before), 4),
        "mean_matched_vs_decoy_margin_after": round(float(bridge_rec.mean_matched_vs_decoy_margin_after), 4),
    }
    return str(up_l), key_entries_lam, qry_entries_lam, metrics, bridge_rec


@torch.no_grad()
def _guard_binding_margins(model, manifest, selected, metrics):
    """Measure the NoPE contribution to native QK logits at each bound column vs same-table decoys."""
    attn = _get_layers(model)[metrics['gqa_layer']].self_attn
    hd, rotary_fraction = _resolve_gqa_geometry(model, attn, attn.o_proj.weight.shape[1])
    start_dim = int(hd * rotary_fraction)
    heads = metrics['copy_heads']
    group_size = attn.o_proj.weight.shape[1] // attn.k_proj.weight.shape[0]
    key_heads = [head // group_size for head in heads]
    queries, keys, scores = [], [], {}
    def capture(store, indices):
        def hook(module, inputs, output):
            store.append(output[0, :, indices, start_dim:].detach().float().cpu())
        return hook
    with CartridgeBankMounter(model, manifest) as mounter, \
            attn.q_norm.register_forward_hook(capture(queries, heads)), \
            attn.k_norm.register_forward_hook(capture(keys, key_heads)):
        for _, tape, cur, _ in selected:
            start = cur.select if metrics['full_select_span_from_pos0'] else cur.join
            pairs = [(src, dest, decoys) for src, dest, decoys in cur.column_edges
                     if start is not None and start <= dest < cur.end]
            if not pairs:
                continue
            queries.clear()
            keys.clear()
            stop = max(dest for _, dest, _ in pairs) + 1
            replay_tape(model, mounter, manifest, tape, stop=stop)
            q, k = torch.cat(queries), torch.cat(keys)
            if len(q) != stop or len(k) != stop:
                raise ValueError(f'{tape.fixture}: GQA Q/K hook token count disagrees with native tape')
            scores[tape.fixture] = [
                float(((k[src] - k[list(decoys)].mean(dim=0)) * q[dest]).sum(dim=-1).mean() * attn.scaling)
                for src, dest, decoys in pairs]
    return scores


def _guard_binding_receipt(model, candidate, placed, guard_tapes, metrics):
    # The ablation retains all other deployed slots, including those in the same banks and layer.
    upstream = dict(candidate, banks=dict(candidate['banks']))
    layer = str(metrics['upstream_layer'])
    for bank, entries in placed.items():
        removed = {id(entry) for entry in entries}
        layers = candidate['banks'][bank]
        others = [entry for entry in layers[layer] if id(entry) not in removed]
        if len(layers[layer]) - len(others) != len(removed):
            raise ValueError(f'S2 ablation cannot identify its deployed slots in {bank}')
        upstream['banks'][bank] = dict(layers, **{layer: others})
    full = metrics['full_select_span_from_pos0']
    selected = _select_read_tapes(guard_tapes, full_select=full, match_columns=True)
    before = _guard_binding_margins(model, upstream, selected, metrics)
    after = _guard_binding_margins(model, candidate, selected, metrics)
    groups, count, upstream_sum, candidate_sum = [], 0, 0., 0.
    for (world, entry, is_join), tape, _, _ in selected:
        a, b = before.get(tape.fixture, []), after.get(tape.fixture, [])
        if len(a) != len(b):
            raise ValueError(f'{tape.fixture}: upstream and S2 measured different bound edges')
        count += len(a)
        upstream_sum += sum(a)
        candidate_sum += sum(b)
        groups.append(dict(world=world, entry=entry, fixture=tape.fixture, query_kind='join' if is_join else 'single',
                           pairs=len(a), upstream=sum(a)/len(a) if a else None, candidate=sum(b)/len(b) if b else None))
    by_entry = {}
    for entry in ('cold', 'warm'):
        subset = [group for group in groups if group['entry'] == entry and group['pairs']]
        pairs = sum(group['pairs'] for group in subset)
        by_entry[entry] = dict(pairs=pairs, **{
            'mean_' + arm: sum(g['pairs'] * g[arm] for g in subset) / pairs if pairs else None
            for arm in ('upstream', 'candidate')})
    attn = _get_layers(model)[metrics['gqa_layer']].self_attn
    return dict(pairs=count, mean_upstream=upstream_sum/count if count else None,
                mean_candidate=candidate_sum/count if count else None, groups=groups, by_entry=by_entry,
                checkpoint_forward_dtype=str(attn.k_proj.weight.dtype))


def _render_guard_binding(binding, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    colors = {'upstream': '#566473', 'candidate': '#216e61'}
    for arm, offset in [('upstream', -.18), ('candidate', .18)]:
        x, y = [], []
        for index, entry in enumerate(('cold', 'warm')):
            mean = binding['by_entry'][entry]['mean_' + arm]
            if mean is not None:
                x.append(index + offset)
                y.append(mean)
        ax.bar(x, y, width=.32, color=colors[arm], label='S2 mounted' if arm == 'candidate' else 'S2 ablated')
    ax.axhline(0, color='#555555', linewidth=.7)
    ax.set_xticks([0, 1], [f"{entry.capitalize()} ({binding['by_entry'][entry]['pairs']} edges)"
                            for entry in ('cold', 'warm')])
    ax.set(ylabel='Mean matched – decoy NoPE logit', title='Held-out DDL-to-READ column binding')
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def _fused_bank_slices(dynamic, layer, fused):
    """S4 packs permanent slots first, then source banks alphabetically and entries by slot."""
    start = len((dynamic.get('permanent_static') or {}).get(layer, []))
    slices = {}
    for bank, layers in sorted(dynamic['banks'].items()):
        source = sorted(layers.get(layer, []), key=lambda entry: entry['slot_lo'])
        stop = start + len(source)
        if source:
            for old, new in zip(source, fused[start:stop], strict=True):
                if (old.get('obligation_id') != new.get('obligation_id') or
                        old['slot_hi'] - old['slot_lo'] != new['slot_hi'] - new['slot_lo']):
                    raise ValueError(f'static slots lost {bank} obligation provenance on layer {layer}')
            slices[bank] = slice(start, stop)
        start = stop
    if start != len(fused):
        raise ValueError(f'static slots lost bank provenance on layer {layer}')
    return slices


@torch.no_grad()
def _verify_static_guard(dynamic, static, tensors, meta, guard, replay):
    """Evaluate frozen fused slots on odd worlds, including the measured SQL release rows."""
    world_ids = meta['row_trajectory_ids']
    indices = [i for i, w in enumerate(world_ids) if w in guard]
    bank_labels = [meta['capture_row_banks'][i] for i in indices]
    if not indices:
        raise ValueError("static fusion requires held-out physical worlds")
    max_error, max_leak, count, dim = 0., 0., 0, None
    for layer, fused in static['permanent_static'].items():
        def weights(entries):
            return [tuple(torch.as_tensor(e[k], dtype=torch.float32) for k in ('w_gate', 'w_up', 'w_down'))
                    for e in entries]

        sources = {bank: weights(layers[layer]) for bank, layers in sorted(dynamic['banks'].items())
                   if layers.get(layer)}
        permanent = weights((dynamic.get('permanent_static') or {}).get(layer, []))
        fused_mats = weights(fused)
        slices = _fused_bank_slices(dynamic, layer, fused)
        fused_by_bank = {bank: fused_mats[span] for bank, span in slices.items()}
        groups = []
        if f'activations.{layer}' in tensors:
            groups.append((tensors[f'activations.{layer}'][indices], bank_labels))
        if layer in replay:
            extra = replay[layer]
            if sources and not extra.sql_detach_rows:
                raise ValueError(f"held-out static fusion lacks a SQL release on layer {layer}")
            groups.append((extra.activations, extra.labels))
        elif sources:
            raise ValueError(f"held-out static fusion lacks replay on layer {layer}")
        measured = set()
        for values, labels in groups:
            if len(labels) != len(values):
                raise ValueError("held-out fusion labels and activations differ in length")
            dim = values.shape[1]
            for bank in set(labels):
                bank_idx = [i for i, label in enumerate(labels) if label == bank]
                measured.add(bank)
                for start in range(0, len(bank_idx), 512):
                    x = values[bank_idx[start:start + 512]].detach().float().cpu()
                    x_bf = x.bfloat16()
                    dyn = _eval_bf16_mats(x_bf, permanent + sources.get(bank, []), dim)
                    stat = _eval_bf16_mats(x_bf, fused_mats, dim)
                    leak = torch.zeros_like(x)
                    for owner, matrices in fused_by_bank.items():
                        if owner != bank:
                            for wg, wu, wd in matrices:
                                leak += (torch.nn.functional.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
                    error = (stat - dyn).norm(dim=-1).max()
                    cross = leak.norm(dim=-1).max()
                    if not torch.isfinite(error) or not torch.isfinite(cross):
                        raise ValueError(f"nonfinite held-out static fusion at layer {layer} bank {bank}")
                    max_error, max_leak = max(max_error, float(error)), max(max_leak, float(cross))
                    count += len(x)
        if not groups or not set(sources).issubset(measured):
            raise ValueError(f"missing held-out bank inputs on layer {layer}")
    if not count:
        raise ValueError("no held-out static fusion rows")
    scale = max(1., (dim / 1024.) ** .5)
    if max_error > .10 * scale or max_leak > .04 * scale:
        raise ValueError(f"held-out static fusion exceeds tolerance: bf16={max_error}, cross-bank={max_leak}")
    return dict(world_ids=sorted(guard), layer_rows=count, max_bisimulation_error_l2_bf16=max_error,
                max_cross_bank_leak_l2_f32=max_leak)


def _publish_static_candidate(path, fused, dynamic, tensors, meta, guard, replay, *, model, plan, guard_tapes, dynamic_path=None):
    """Publish the verified bytes only after parity and native router margins both pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in fused.items() if key != 'static_manifest'}
    with TemporaryDirectory(prefix='.v6-static-', dir=path.parent) as stage:
        staged = Path(stage) / path.name
        write_json(staged, fused.pop('static_manifest'), compact=True)
        with staged.open('rb') as source:
            summary['candidate_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
            source.seek(0)
            candidate = json.load(source)
        try:
            summary['held_out'] = _verify_static_guard(dynamic, candidate, tensors, meta, guard, replay)
        except (ValueError, RuntimeError) as exc:
            return dict(summary, status='failed', failures=[str(exc)])
        layer = str(plan['target_layer'])
        ranges = _fused_bank_slices(dynamic, layer, candidate['permanent_static'].get(layer, []))
        rails = dict(status='passed', failures=[])
        try:
            verify_published_router(rails, model, candidate, plan, meta['obligations'], guard_tapes,
                                    row_worlds=meta['row_trajectory_ids'], decisions=meta['oracle_decisions'],
                                    permanent_router_slice=ranges.get('OrientTrunk', slice(0, 0)))
        except (ValueError, RuntimeError) as exc:
            rails['deployed_held_out_router'] = dict(status='failed', reason=str(exc))
            rails['failures'].append(str(exc))
        summary['held_out_router'] = rails['deployed_held_out_router']
        if rails['failures']:
            return dict(summary, status='failed', failures=rails['failures'])
        if dynamic_path is not None:
            staged_dynamic = Path(stage) / dynamic_path.name
            write_json(staged_dynamic, dynamic, compact=True)
            staged_dynamic.replace(dynamic_path)
        try:
            staged.replace(path)
        except OSError:
            if dynamic_path is not None:
                dynamic_path.unlink()
            raise
    return dict(summary, status='passed', static_cartridge_path=str(path))


def _supplemental_fusion_layers(manifest, tensors):
    needed = {int(layer) for layers in manifest['banks'].values() for layer, entries in layers.items() if entries}
    needed.update(int(layer) for layer, entries in (manifest.get('permanent_static') or {}).items()
                  if entries and f'activations.{layer}' not in tensors)
    return sorted(needed)


def fuse_v6_manifest_two_tier(
    manifest: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    row_banks: Sequence[str],
    extra_layer_rows: dict[str, SupplementalFusionRows] | None = None,
    *, model=None, probe_token_ids=None,
) -> dict[str, Any]:
    """Fuse `{aux_layer, target_layer}` on the full capture corpus and merge supplemental layers cleanly."""
    cap_layers = {k.split(".", 1)[1] for k in tensors if k.startswith("activations.")}
    fuse_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Stratified per-bank row cap (`<= 320` rows/bank => `min(m, d) <= 320` in `svd(z_pos)`, `100x` faster IRLS/SVD):
    rb_list = list(row_banks)
    keep_idx: list[int] = []
    for b_u in sorted(set(rb_list)):
        b_rows = [i for i, b in enumerate(rb_list) if b == b_u]
        stride = max(1, len(b_rows) // 320)
        keep_idx.extend(b_rows[::stride][:320])
    keep_idx.sort()
    keep_t = torch.tensor(keep_idx, dtype=torch.long)
    row_banks = [rb_list[i] for i in keep_idx]
    tensors = {k: (v[keep_t].to(fuse_dev) if k.startswith("activations.") else v) for k, v in tensors.items()}
    first_act = next(v for k, v in tensors.items() if k.startswith("activations."))
    width_scale = max(1.0, (float(first_act.shape[1]) / 1024.0) ** 0.5)
    leak_tol = 0.04 * width_scale
    bisim_tol = 0.10 * width_scale
    permanent = manifest.get('permanent_static') or {}
    slot_layers = set(permanent).union(*(layers.keys() for layers in manifest['banks'].values()))
    extra_layer_rows = extra_layer_rows or {}
    for layer in _supplemental_fusion_layers(manifest, tensors):
        if str(layer) not in extra_layer_rows:
            raise ValueError(f'Missing supplemental fusion rows for layer {layer}')
    capture_only = (slot_layers & cap_layers) - extra_layer_rows.keys()
    tiers = [(capture_only, tensors, row_banks)] if capture_only else []
    guard_tensors = dict(tensors)
    for layer in sorted(slot_layers - capture_only, key=int):
        replay = extra_layer_rows[layer]
        labels, activations = replay.labels, replay.activations.to(fuse_dev)
        if any(layers.get(layer) for layers in manifest['banks'].values()) and (not replay.sql_detach_rows or any(
                type(index) is not int or not 0 <= index < len(labels) or labels[index] != 'Base' for index in replay.sql_detach_rows)):
            raise ValueError(f'Missing replayed Base SQL detach boundary on layer {layer}')
        if layer in cap_layers:
            labels = [*row_banks, *labels]
            activations = torch.cat((tensors[f'activations.{layer}'], activations))
        layer_tensors = {f'activations.{layer}': activations}
        tiers.append(({layer}, layer_tensors, labels))
        guard_tensors.update(layer_tensors)
    if not tiers:
        raise ValueError('Static fusion requires at least one layer with slots')
    receipts = []
    for layers, tier_tensors, labels in tiers:
        banks = {name: {key: entries for key, entries in layer_map.items() if key in layers}
                 for name, layer_map in manifest['banks'].items() if layers.intersection(layer_map)}
        tier = dict(manifest, banks=banks, permanent_static={key: permanent[key] for key in layers if key in permanent})
        receipts.append(fuse_banks_into_static_manifest(tier, tier_tensors, labels, bisimulation_tol_bf16=bisim_tol,
                                                        max_cross_bank_leak_f32=leak_tol))
    static_manifest = dict(receipts[0].static_manifest, permanent_static={key: slots for receipt in receipts
                           for key, slots in receipt.static_manifest['permanent_static'].items()})
    total_cols = sum(receipt.total_static_columns for receipt in receipts)
    max_slots = max(receipt.total_static_slots for receipt in receipts)
    max_leak = max(receipt.max_cross_bank_leak_l2_f32 for receipt in receipts)
    max_bisim = max(receipt.max_bisimulation_error_l2_bf16 for receipt in receipts)

    static_manifest["widened_slots"] = max_slots
    validate_mlp_bundle_tensors(static_manifest, base_m=manifest['base_intermediate_size'], d_model=first_act.shape[1],
                                num_layers=len(_get_layers(model)) if model is not None else max(map(int, static_manifest['permanent_static'])) + 1)
    guard = verify_deployed_bf16_bank_guard({}, guard_tensors, permanent_static=static_manifest['permanent_static'],
                                            model=model, probe_token_ids=probe_token_ids)
    if guard['total_columns_checked'] != total_cols:
        raise ValueError('Fused bf16 guard did not verify every static column')
    receipt = {key: val for key, val in guard.items() if key != 'banks'}
    if static_manifest.get('header') is not None:
        static_manifest['header']['bf16_guard_receipt'] = receipt
    return {
        'bf16_guard_receipt': receipt,
        "total_static_slots": max_slots,
        "total_static_columns": total_cols,
        "max_cross_bank_leak_l2_f32": round(max_leak, 6),
        "max_bisimulation_error_l2_bf16": round(max_bisim, 6),
        "static_manifest": static_manifest,
    }


@torch.no_grad()
def _capture_supplemental_bank_rows(model, manifest, supp_layers, tapes) -> dict[str, SupplementalFusionRows]:
    """Measure bank inputs and the first Base token after each released SQL payload."""
    if not supp_layers:
        return {}
    selected = {}
    for tape in sorted(tapes, key=lambda t: (len(t.ids), t.fixture)):
        selected.setdefault((tape.world_id, tape.decision['expected_mode']), tape)
    if not selected:
        raise ValueError("supplemental fusion requires operational fit tapes")

    rows = {li: [] for li in supp_layers}
    sampled = {li: [] for li in supp_layers}
    labels, detach_rows = [], []
    handles = [_get_layers(model)[li].mlp.register_forward_pre_hook(
        lambda _, inp, li=li: sampled[li].append(inp[0][0].detach().float().cpu())) for li in supp_layers]
    try:
        with CartridgeBankMounter(model, manifest) as mounter:
            for tape in selected.values():
                for chunks in sampled.values():
                    chunks.clear()
                replay_tape(model, mounter, manifest, tape)
                if any(len(chunks) != len(tape.spans) for chunks in sampled.values()):
                    raise ValueError(f"{tape.fixture}: missing per-span supplemental activations")
                for index, span in enumerate(tape.spans):
                    length = span.stop - span.start
                    if any(chunks[index].shape[0] != length for chunks in sampled.values()):
                        raise ValueError(f"{tape.fixture}: supplemental activation/token count mismatch")
                    if (span.role == 'close' and span.bank == 'Base' and index and
                            tape.spans[index - 1].bank in ('ModePayload:Probe', 'ModePayload:Read', 'ModePayload:Write')):
                        detach_rows.append(len(labels))
                    for li in supp_layers:
                        rows[li].append(sampled[li][index])
                    labels.extend([span.bank] * length)
    finally:
        for handle in handles:
            handle.remove()
    return {str(li): SupplementalFusionRows(labels, torch.cat(chunks), tuple(detach_rows)) for li, chunks in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile Portia v6 dynamic & static SQL cartridges (`S1 + S2 + S3 + S4`).")
    ap.add_argument("--captures", required=True, type=Path)
    ap.add_argument("--plan-source", choices=("fresh", "embedded"), default="fresh")
    ap.add_argument("--tag", required=True, choices=tuple(_SCALE_CONFIGS))
    ap.add_argument("--model", default=None, help="Canonical HF model ID (defaults to the Base model for --tag)")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--pair-weight", type=float, default=350.0)
    ap.add_argument("--skip-static-fusion", action="store_true")
    args = ap.parse_args()
    try:
        resolve_scale_config(args.tag, args.model)
    except ValueError as err:
        ap.error(str(err))

    with _reserve_tag(args.out_root, args.tag):
        _run_v6_pipeline(args)


def _run_v6_pipeline(args: argparse.Namespace) -> None:
    _, model_id = resolve_scale_config(args.tag, args.model)
    cart_suffix = f"{args.tag}_base" if model_id.lower().endswith("-base") else args.tag
    for kind in ('dynamic', 'static'):
        artifact = args.out_root / "cartridges_v6" / f"portia_v6_{kind}_cartridge_{cart_suffix}.json"
        if artifact.exists():
            raise FileExistsError(f'refusing mixed outputs; choose a fresh --out-root ({artifact})')
    meta, tensors = load_capture_bundle(args.captures)
    require_compilable_capture(meta)
    if meta["model_family"] != model_id or not meta.get("_opened_sidecar_bytes_sha256"):
        raise ValueError(f"Expected {model_id} capture with verified safetensors, got {meta.get('model_family')!r}")
    wire_style = resolve_qwen_wire_style(model_id=model_id, meta=meta)
    target_layer = int(meta["obligations"][0]["layer"])
    traj_ids = meta["row_trajectory_ids"]
    worlds = set(traj_ids)
    if len(worlds) < 2:
        raise ValueError(f"{args.tag}: expected >= 2 CalibrationTrain worlds, got {len(worlds)}")
    fit = {i for i in worlds if i % 2 == 0}
    guard = worlds - fit
    if not fit or not guard:
        raise ValueError("both even fit and odd guard worlds required")

    plan_path = (args.out_root / f"plan_v6_{args.tag}.json").resolve()
    plan = freeze_plan(args.plan_source, args.captures, meta, plan_path)
    aux_layer = int(plan["aux_layer"])

    from transformers.utils import cached_file
    snapshot = Path(cached_file(model_id, "config.json", revision=meta["checkpoint_revision"], local_files_only=True)).parent
    if not meta["checkpoint_revision"] or snapshot.name != meta["checkpoint_revision"]:
        raise ValueError(f"cannot verify capture checkpoint revision against {snapshot}")
    model, tokenizer, resolved_path = load_qwen_for_mech_interp(str(snapshot), device="cuda" if torch.cuda.is_available() else "cpu")

    fork = result_contract(plan, tokenizer)
    fork_rows = result_rows(meta, traj_ids, fork, tokenizer)
    abstain, starter_audit = calibration_audit(plan, tokenizer, meta, model)
    tapes = load_operational_tapes(meta, tokenizer)
    fit_tapes = tuple(tape for tape in tapes if tape.world_id in fit)
    guard_tapes = tuple(tape for tape in tapes if tape.world_id in guard)

    # The transport probes end at the actual router cursor. Preserve their full history and
    # recorded BPE segmentation so truncation cannot erase the observation under test.
    probes_by_world = {}
    for tape in fit_tapes:
        cursor = next((span for span in reversed(tape.spans)
                       if span.bank == 'OrientTrunk' and span.marker is not None), None)
        if cursor is not None:
            key = (tape.world_id, tape.decision['entry'], bool(tape.observations))
            previous = probes_by_world.get(key)
            if previous is None or cursor.marker + 1 < len(previous):
                probes_by_world[key] = list(tape.ids[:cursor.marker + 1])
    if not probes_by_world:
        raise ValueError("S1 transport requires recorded router cursors from fit worlds")
    probe_seqs = [probes_by_world[world] for world in sorted(probes_by_world)]
    probe_ids = probe_seqs[0]
    d_model = int(plan["d_model"])
    v_top = _extract_top_vocab_basis(meta, tensors, d_model, top_k=96, model=model)
    transport_rec = fit_laminar_transport_basis(
        model, aux_layer, target_layer, probe_seqs, v_top, num_carriers=min(8, max(2, d_model // 256)), probe_subspace_rank=24
    )
    print(
        f"[{args.tag}] S1 Transport L{aux_layer}->L{target_layer}: gains={[round(g, 3) for g in transport_rec.singular_gains[:4]]} "
        f"identity_cos={[round(c, 3) for c in transport_rec.identity_cos_by_carrier[:4]]} forb_leak={transport_rec.max_forb_leak:.2e}",
        flush=True,
    )

    # Compile Wave-B core (`Mode::Probe Write > Read` + graduated `Abstain` ledge) + Machine-1 + Station S2 full-`SELECT` bridge
    options = dict(
        preloaded_bundle=(meta, tensors), max_target_orient_slots=DYNAMIC_SLOT_CAP - 2, model=model, tokenizer=tokenizer,
        circuit_plan_path=plan_path, prefer_fresh_rust_plan=False, pair_weight=args.pair_weight,
        enable_unblending_clutches=True, enable_toolobs_decay_scrub=True, probe_token_ids=probe_ids,
    )
    core_cv = compile_fisher_cartridge_from_captures(
        args.captures, fit_trajs=fit, guard_trajs=guard, retain_guard_inputs=True, **options
    )
    manifest = core_cv["manifest"]

    # Causal Stage A (`aux_layer` L15/L19/L23): Run Station S3 leave-one-organ-out ablation BEFORE fitting
    # downstream `Station S2` (`L18/L26`) or `Machine-1` (`L21/L29` + `L22/L30`) so downstream organs see
    # the exact final pruned upstream activations (`f_aux >=> f_S2 >=> f_M1`).
    core_target = manifest['banks'].get('OrientTrunk', {}).get(str(target_layer), [])
    orient_slices = build_orient_ablation_slices(manifest, aux_layer, target_layer, len(core_target))
    ablation_rep: OrganAblationReport = evaluate_and_prune_organ_slices(
        manifest, meta, tensors, traj_ids, fit, orient_slices, model=model, replay_tapes=fit_tapes, tokenizer=tokenizer
    )
    pruned_manifest = ablation_rep.pruned_manifest
    guard_inputs = dict(core_cv['guard_inputs'])
    if any(spec.organ_name == 'toolobs_decay_scrub' for spec in orient_slices):
        surviving = pruned_manifest['banks'].get('Prefill:ToolObs', {}).get(str(aux_layer), [])
        if not any(entry.get('guard_organ') == 'toolobs_decay_scrub' for entry in surviving):
            negatives = dict(guard_inputs['synthetic_guard_rows'])
            negatives.pop(f'negative_rows.Prefill:ToolObs.{aux_layer}.toolobs_decay_scrub')
            guard_inputs['synthetic_guard_rows'] = negatives
    print(
        f"[{args.tag}] S3 Ablation: cols {ablation_rep.baseline_columns} -> {ablation_rep.pruned_columns}, "
        f"min_q05 {ablation_rep.baseline_min_q05_margin:+.3f} -> {ablation_rep.pruned_min_q05_margin:+.3f}, "
        f"bleed {ablation_rep.baseline_max_bleed_l2:.3f} -> {ablation_rep.pruned_max_bleed_l2:.3f}",
        flush=True,
    )

    # Causal Stage B (`ml2 = gqa_l - 1` = L18/L26 < `ml1` = L21/L29): Fit Station S2 full-`SELECT` NoPE bridge
    replay_rows: dict[str, torch.Tensor] = {}
    bridge_cfg = plan.get("relational_epistemic_bridge") or {}
    rank_r = int(bridge_cfg.get("rank_r", 4))
    full_from_pos0 = bool(bridge_cfg.get("full_select_span_from_pos0", True))
    ml2, s2_key, s2_qry, s2_metrics, _s2_rec = harvest_and_compile_full_select_relational_bridge(
        meta, tensors, pruned_manifest, target_layer=target_layer, rank_r=rank_r, full_select_from_pos0=full_from_pos0,
        model=model, guard_rows=replay_rows, tapes=tapes,
    )
    placed_s2 = {
        "Prefill:ToolObs": add_machine_entries(pruned_manifest, "Prefill:ToolObs", ml2, s2_key),
        "ModePayload:Read": add_machine_entries(pruned_manifest, "ModePayload:Read", ml2, s2_qry),
    }
    # Round upstream (`aux_layer` + `S2`) banks to deployed `bf16` BEFORE Machine-1 captures `L21/L29` rows
    # so `f32 -> bf16` upstream quantization cannot shift downstream gate boundaries:
    _sync_manifest_guard_header(pruned_manifest, {**replay_rows, **tensors}, model, probe_ids, guard_inputs)
    print(
        f"[{args.tag}] S2 Relational Bridge L{ml2}->GQA L{s2_metrics['gqa_layer']} (full_select={full_from_pos0}, r={s2_metrics['rank_r']}): "
        f"margin {s2_metrics['mean_matched_vs_decoy_margin_before']:+.3f} -> {s2_metrics['mean_matched_vs_decoy_margin_after']:+.3f}",
        flush=True,
    )

    # Causal Stage C (`ml1` = L21/L29 + `target_layer` = L22/L30): Fit Machine-1 with pruned `aux_layer` & `S2` mounted!
    ml1, obs, recv, eye, m1_metrics = compile_machine1_cgs2_and_cardinality_organ(
        meta, tensors, pruned_manifest, target_layer=target_layer, model=model, tokenizer=tokenizer,
        guard_rows=replay_rows, tapes=tapes,
    )
    obs = add_machine_entries(pruned_manifest, "Prefill:ToolObs", ml1, obs)
    recv = add_machine_entries(pruned_manifest, "OrientTrunk", ml1, recv)
    eye = add_machine_entries(pruned_manifest, "OrientTrunk", target_layer, eye)

    deployed_guard = _sync_manifest_guard_header(pruned_manifest, {**replay_rows, **tensors}, model, probe_ids, guard_inputs)
    m1_metrics.update(
        recapture_machine1_grazing(
            model, tokenizer, pruned_manifest, int(ml1), obs, recv, eye, m1_metrics["mem_heads"],
            tapes=guard_tapes, verified_pairs=meta['sibling_pairs']['records']
        )
    )
    machines = {"machine1": m1_metrics, "machine2": s2_metrics}

    out_gate = args.out_root / f"gate1_v6_{args.tag}"
    out_gate.mkdir(parents=True, exist_ok=True)
    s2_metrics['guard_binding'] = _guard_binding_receipt(model, pruned_manifest, placed_s2, guard_tapes, s2_metrics)
    _render_guard_binding(s2_metrics['guard_binding'], out_gate / 's2_held_out_column_binding.png')
    cf = compute_ribbon_crossfire_and_tail_margins(pruned_manifest, meta, tensors, traj_ids, guard, model=model)
    sil = v5_silence(pruned_manifest, meta, tensors, traj_ids, guard, fork, fork_rows, plan=plan)
    shd = v5_shadow(model, tokenizer, pruned_manifest, fork, abstain, tapes=guard_tapes)
    render_v5_card(sil, shd, out_gate / "fig6_payload_cursor_shadowing_and_interior_silence.png")
    rails = assess_rails(pruned_manifest, deployed_guard, core_cv["coaxial_l15_metrics"], sil, machines,
                         plan=plan, obligations=meta["obligations"], core_cv=core_cv["diagnostics"])
    verify_published_router(rails, model, pruned_manifest, plan, meta["obligations"], guard_tapes,
                            row_worlds=traj_ids, decisions=meta['oracle_decisions'])
    provenance = dict(model=model_id, checkpoint_revision=meta['checkpoint_revision'], wire_style=wire_style,
                      capture_sha256=meta['_opened_capture_bytes_sha256'], sidecar_sha256=meta['_opened_sidecar_bytes_sha256'],
                      plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                      fit_world_ids=sorted(fit), guard_world_ids=sorted(guard))
    if rails["failures"]:
        write_json(out_gate / "xray_summary.json", _report_values(dict(rails=rails, provenance=provenance,
                   core_cv_diagnostics=core_cv["diagnostics"], **machines)))
        raise RuntimeError(f"v6 {args.tag} Gate-1 failed: {rails['failures']}")

    dyn_path = args.out_root / "cartridges_v6" / f"portia_v6_dynamic_cartridge_{cart_suffix}.json"

    static_summary: dict[str, Any] = {"status": "skipped", "reason": "--skip-static-fusion"}
    if not args.skip_static_fusion:
        try:
            supp_layers = _supplemental_fusion_layers(pruned_manifest, tensors)
            extra_rows = _capture_supplemental_bank_rows(model, pruned_manifest, supp_layers, fit_tapes)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fit_indices = [i for i, world in enumerate(traj_ids) if world in fit]
            fit_activations = {key: rows[fit_indices] for key, rows in tensors.items() if key.startswith("activations.")}
            fit_banks = [meta["capture_row_banks"][i] for i in fit_indices]
            fused = fuse_v6_manifest_two_tier(pruned_manifest, fit_activations, fit_banks, extra_rows,
                                              model=model, probe_token_ids=probe_ids)
            stat_path = args.out_root / "cartridges_v6" / f"portia_v6_static_cartridge_{cart_suffix}.json"
            held_out_replay = _capture_supplemental_bank_rows(model, pruned_manifest, supp_layers, guard_tapes)
            static_summary = _publish_static_candidate(stat_path, fused, pruned_manifest, tensors, meta, guard,
                                                      held_out_replay, model=model, plan=plan, guard_tapes=guard_tapes, dynamic_path=dyn_path)
            print(f"[{args.tag}] S4 Static Fusion: {static_summary}", flush=True)
        except Exception as exc:
            static_summary = {"status": "failed", "reason": str(exc)}
            print(f"[{args.tag}] S4 Static Fusion failed: {static_summary}", flush=True)

    if static_summary["status"] == "failed":
        failures = static_summary.get("failures") or [static_summary["reason"]]
        rails = dict(rails, status="failed", failures=[*rails["failures"], *failures])
    elif args.skip_static_fusion:
        write_json(dyn_path, pruned_manifest, compact=True)

    ablation_table = [
        {
            "organ_name": r.organ_name,
            "verdict": str(r.verdict),
            "columns_removed": r.columns_removed,
            "delta_min_q05_margin": round(r.delta_min_q05_margin, 4),
            "ablated_worst_min_margin": round(r.ablated_worst_min_margin, 4),
            "ablated_max_bleed_l2": round(r.ablated_max_bleed_l2, 4),
            "worst_rule_after_ablation": r.worst_rule_after_ablation,
        }
        for r in ablation_rep.rows
    ]
    summary = {
        "tag": args.tag,
        **provenance,
        "checkpoint_path": str(resolved_path),
        "plan_source": args.plan_source,
        "rails": rails,
        "s1_transport": {
            "src_layer": transport_rec.src_layer,
            "dst_layer": transport_rec.dst_layer,
            "singular_gains": [round(g, 5) for g in transport_rec.singular_gains],
            "identity_cos_by_carrier": [round(c, 5) for c in transport_rec.identity_cos_by_carrier],
            "max_forb_leak": transport_rec.max_forb_leak,
        },
        "s2_relational_bridge": s2_metrics,
        "s3_ablation": {
            "baseline_columns": ablation_rep.baseline_columns,
            "pruned_columns": ablation_rep.pruned_columns,
            "baseline_min_q05_margin": round(ablation_rep.baseline_min_q05_margin, 4),
            "pruned_min_q05_margin": round(ablation_rep.pruned_min_q05_margin, 4),
            "baseline_max_bleed_l2": round(ablation_rep.baseline_max_bleed_l2, 4),
            "pruned_max_bleed_l2": round(ablation_rep.pruned_max_bleed_l2, 4),
            "rows": ablation_table,
            "native_router_replay_fixtures": list(ablation_rep.replay_fixtures),
        },
        "s4_static_fusion": static_summary,
        "crossfire": cf,
        "silence": sil,
        "shadowing": shd,
        "core_cv_diagnostics": core_cv["diagnostics"],
        "starter_audit": starter_audit,
        "dynamic_cartridge_path": str(dyn_path) if not rails["failures"] else None,
    }
    write_json(out_gate / "xray_summary.json", _report_values(summary))
    if rails["failures"]:
        raise RuntimeError(f"v6 {args.tag} S4 static fusion failed: {rails['failures']} (see {out_gate / 'xray_summary.json'})")
    print(f"[v6] DONE {args.tag}: dynamic={dyn_path}", flush=True)


if __name__ == "__main__":
    main()
