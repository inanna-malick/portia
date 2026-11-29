"""Compile three SQL v5 rungs from a CalibrationTrain sidecar and its frozen Rust plan.

v5a fits the Fisher core with positive neutral carriers and Gram-whitened readouts.
v5b adds mode separation, observation decay control, DeltaNet CGS2 deflation,
cardinality signals and a final GQA query-gate eyelid without editing the unembedding.
v5c adds a NoPE[64:256] JOIN bus with a rank-capped truncated-SVD projection
and opens the selected GQA copy heads.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import torch

SCRIPT_ROOT = Path(os.environ.get("PORTIA_SCRIPTS", Path(__file__).resolve().parents[2]))
if not (SCRIPT_ROOT / "mech_interp").is_dir():
    raise RuntimeError(f"Missing Portia scripts at {SCRIPT_ROOT}")
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from mech_interp.fisher_compiler import (
    compile_fisher_cartridge_from_captures,
    evaluate_existing_cartridge_on_split,
    load_capture_bundle,
    render_fisher_vs_conic_diagnostics_figure,
)
from mech_interp.model_hooks import load_qwen_for_mech_interp
from mech_interp.workbench.attribution import run_repeated_turn_deltanet_and_gqa_xray
from mech_interp.workbench.ribbon import (
    compute_ribbon_crossfire_and_tail_margins,
    render_ribbon_crossfire_and_post_router_gqa_card,
)

from .diagnostics_and_rails import (
    _sync_manifest_guard_header, assess_rails, calibration_audit, freeze_plan,
    render_v5_card, v5_shadow, v5_silence,
)
from .machine1_deltanet_eyelid import Machine1ReplayError, compile_machine1_cgs2_and_cardinality_organ, recapture_machine1_grazing
from .machine2_nope_join_bus import compile_machine2_nope_relational_join_bus
from .wire_templates import result_contract, result_rows


MODELS = {tag: f"Qwen/Qwen3.5-{size}B-Base" for tag, size in (("9b", "9"), ("4b", "4"), ("2b", "2"), ("08b", "0.8"))}


def add_machine_entries(manifest, bank, layer, additions):
    entries = manifest['banks'].setdefault(bank, {}).setdefault(str(layer), [])
    cursor = max((e['slot_hi'] for e in entries), default=manifest['base_intermediate_size'])
    placed = []
    for entry in additions:
        width = len(entry['w_gate'])
        placed.append(dict(entry, slot_lo=cursor, slot_hi=cursor + width))
        cursor += width
    entries.extend(placed)
    return placed


def write_json(path, obj, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, allow_nan=False, indent=None if compact else 2)
        f.write('\n')
    tmp.replace(path)


def _report_values(value):
    """Keep non-finite measurements legible in diagnostic JSON, never in weights."""
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('Inf' if value > 0 else '-Inf')
    if isinstance(value, dict):
        return {key: _report_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_report_values(item) for item in value]
    return value


@contextmanager
def _report_replay_failure(out, rung, provenance):
    try:
        yield
    except Machine1ReplayError as error:
        message = f'{rung}: {error}'
        summary = out / 'xray_summary.json'
        write_json(summary, dict(rails=dict(status='failed', failures=[message]), provenance=provenance))
        raise RuntimeError(f'{message} (see {summary})') from error


@contextmanager
def _reserve_tag(root, tag):
    """Keep the lock inode stable; closing the descriptor releases it even on process exit."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / f'.compile_{tag}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FileExistsError(f'active SQL compilation for {tag} in {root}') from error
        yield


def main() -> None:
    ap = argparse.ArgumentParser(description='Compile SQL v5 against the harvest Rust plan and CalibrationTrain sidecar.')
    ap.add_argument('--captures', required=True, type=Path)
    ap.add_argument('--plan-source', choices=('embedded', 'fresh'), default='embedded',
                    help='embedded: exact harvest recipe (default, no CLI); fresh: require parity with harvest')
    ap.add_argument('--conic-cartridge', default='none', help='comparison baseline only; none means stock')
    ap.add_argument('--model', help='canonical ID (defaults to tag)')
    ap.add_argument('--tag', required=True, choices=MODELS)
    ap.add_argument('--out-root', required=True, type=Path)
    ap.add_argument('--pair-weight', type=float, default=350.)
    ap.add_argument('--include-legacy-json-controls', action='store_true',
                    help='also render the v5a legacy JSON fig5 control (not used for deployment checks)')
    ap.add_argument('--only-rungs', default='all', help='all | v5a | v5b,v5c; rebuilds prerequisites')
    args = ap.parse_args()
    rungs = ['v5a', 'v5b', 'v5c']
    wanted = rungs if args.only_rungs == 'all' else args.only_rungs.split(',')
    if any(r not in rungs for r in wanted):
        ap.error('unknown or empty rung')
    if args.model and args.model != MODELS[args.tag]:
        ap.error(f'--tag {args.tag} requires --model {MODELS[args.tag]}')
    with _reserve_tag(args.out_root, args.tag):
        _compile_rungs(args, rungs[:max(map(rungs.index, wanted)) + 1])


def _compile_rungs(args, rungs):
    for rung in rungs:
        existing = args.out_root / f'cartridges_{rung}' / f'portia_{rung}_unified_cartridge_{args.tag}_base.json'
        if existing.exists():
            raise FileExistsError(f'refusing mixed outputs; choose a fresh --out-root ({existing})')
    model_id = MODELS[args.tag]
    meta, tensors = load_capture_bundle(args.captures)
    if meta['model_family'] != model_id or not meta.get('_opened_sidecar_bytes_sha256'):
        raise ValueError(f'expected {model_id} capture with verified safetensors')
    layer = int(meta['obligations'][0]['layer'])
    x = tensors[f'activations.{layer}']
    traj_ids = meta['row_trajectory_ids']
    if len(traj_ids) != len(x) or any(type(i) != int or i < 0 for i in traj_ids):
        raise ValueError('explicit capture world IDs required')
    worlds = set(traj_ids)
    if len(worlds) != (24 if args.tag == '08b' else 12):
        raise ValueError(f'{args.tag}: unexpected CalibrationTrain world count: {len(worlds)}')
    fit = {i for i in worlds if i % 2 == 0}; guard = worlds - fit
    if not fit or not guard:
        raise ValueError('both even fit and odd guard worlds required')
    plan_path = (args.out_root / f'plan_{args.tag}.json').resolve()
    plan = freeze_plan(args.plan_source, args.captures, meta, plan_path)
    if plan['target_layer'] != layer or not isinstance(plan['aux_layer'], int):
        raise ValueError('router/auxiliary capture layers do not match frozen plan')
    for required_layer in [layer, plan['aux_layer']]:
        for prefix in ('residuals', 'activations'):
            if tensors[f'{prefix}.{required_layer}'].shape != x.shape:
                raise ValueError(f'unaligned {prefix}.{required_layer}')
    from transformers.utils import cached_file
    snapshot = Path(cached_file(model_id, 'config.json', revision=meta['checkpoint_revision'], local_files_only=True)).parent
    if not meta['checkpoint_revision'] or snapshot.name != meta['checkpoint_revision']:
        raise ValueError(f'cannot verify capture checkpoint revision against {snapshot}')
    model, tokenizer, resolved_path = load_qwen_for_mech_interp(str(snapshot), device='cuda' if torch.cuda.is_available() else 'cpu')
    fork = result_contract(plan, tokenizer)
    fork_rows = result_rows(meta, traj_ids, fork, tokenizer)
    abstain, starter_audit = calibration_audit(plan, tokenizer, meta, model)
    print(f"[{args.tag}] {args.plan_source} plan {plan_path}; RETURN fork {fork['fork_token_offset']}; "
          f"Abstain {abstain['promote_token_id']} = {starter_audit[abstain['name']]['decoded_starter']!r}", flush=True)
    ids = tokenizer.encode('<|im_start|>user\nInspect schema.<|im_end|>\n<|im_start|>assistant\n<think>\n[MODE:', add_special_tokens=False)
    baseline = {'banks': {}} if args.conic_cartridge.lower() in ('none', 'stock') else json.loads(Path(args.conic_cartridge).read_text())
    baseline_diag = evaluate_existing_cartridge_on_split(baseline, meta, x, traj_ids, guard, tensors=tensors, model=model)
    provenance = dict(model=model_id, checkpoint_path=str(resolved_path), capture=str(args.captures),
                      capture_sha256=meta['_opened_capture_bytes_sha256'],
                      sidecar_sha256=meta['_opened_sidecar_bytes_sha256'], plan_path=str(plan_path), plan_source=args.plan_source,
                      sidecar_declared_sha256=(meta.get('activations_safetensors_sha256') or meta.get('sidecar_bytes_sha256')
                                               or plan.get('activations_safetensors_sha256')),
                      plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(), result_fork=fork,
                      fit_world_ids=sorted(fit), guard_world_ids=sorted(guard), pair_weight=args.pair_weight,
                      baseline=args.conic_cartridge, scale_tier=plan['scale_tier'], plan_starters=starter_audit)
    write_json(args.out_root / f'input_audit_{args.tag}.json', provenance)
    synthetic = {}
    machines = {}
    cv_diags = []
    for stage, rung in enumerate(rungs):
        out = args.out_root / f'gate1_{rung}_{args.tag}'
        out.mkdir(parents=True, exist_ok=True)
        path = args.out_root / f'cartridges_{rung}' / f'portia_{rung}_unified_cartridge_{args.tag}_base.json'
        if stage < 2:
            options = dict(preloaded_bundle=(meta, tensors), extra_widened_slots=4 if stage else 0,
                           model=model, tokenizer=tokenizer, circuit_plan_path=plan_path, prefer_fresh_rust_plan=False, pair_weight=args.pair_weight,
                           enable_unblending_clutches=bool(stage), enable_toolobs_decay_scrub=bool(stage), probe_token_ids=ids)
            core_cv = compile_fisher_cartridge_from_captures(args.captures, fit_trajs=fit, guard_trajs=guard, **options)
            cv_diags.append(core_cv['diagnostics'])
            full = compile_fisher_cartridge_from_captures(args.captures, **options)
            manifest = full['manifest']
            if stage:
                with _report_replay_failure(out, rung, provenance):
                    ml, obs, recv, eye, metrics = compile_machine1_cgs2_and_cardinality_organ(
                        meta, tensors, manifest, target_layer=plan['target_layer'], model=model, tokenizer=tokenizer,
                        guard_rows=synthetic)
                obs = add_machine_entries(manifest, 'Prefill:ToolObs', ml, obs)
                recv = add_machine_entries(manifest, 'OrientTrunk', ml, recv)
                eye = add_machine_entries(manifest, 'OrientTrunk', layer, eye)
                machines['machine1'] = metrics
            render_fisher_vs_conic_diagnostics_figure(baseline_diag, cv_diags[0], cv_diags[-1],
                out / 'fig1_core_router_margins.png', cv_label=f'{rung} core, even/odd worlds (prior to machine additions)')
        else:
            ml, join_obs, read, metrics = compile_machine2_nope_relational_join_bus(meta, tensors, manifest,
                target_layer=plan['target_layer'], model=model, tokenizer=tokenizer, guard_rows=synthetic)
            add_machine_entries(manifest, 'Prefill:ToolObs', ml, join_obs)
            add_machine_entries(manifest, 'ModePayload:Read', ml, read)
            machines['machine2'] = metrics
        deployed_guard = (_sync_manifest_guard_header(manifest, {**synthetic, **tensors}, model, ids)
                          if stage else full['bf16_guard_receipt'])
        if stage:
            with _report_replay_failure(out, rung, provenance):
                machines['machine1'].update(recapture_machine1_grazing(model, tokenizer, manifest,
                                            machines['machine1']['upstream_layer'], obs, recv, eye, machines['machine1']['mem_heads']))
        diag_manifest = manifest if stage else core_cv['manifest']
        cf = compute_ribbon_crossfire_and_tail_margins(diag_manifest, meta, tensors, traj_ids, guard, model=model)
        sil = v5_silence(manifest, meta, tensors, traj_ids, guard, fork, fork_rows)
        shd = v5_shadow(model, tokenizer, manifest, fork, abstain)
        render_v5_card(sil, shd, out / 'fig6_payload_cursor_shadowing_and_interior_silence.png')
        legacy_control = stage == 0 and args.include_legacy_json_controls
        if legacy_control:
            legacy = out / 'legacy_json_control'; legacy.mkdir(exist_ok=True)
            dn = run_repeated_turn_deltanet_and_gqa_xray(model, tokenizer, manifest, legacy, target_layer=layer)
            render_ribbon_crossfire_and_post_router_gqa_card(cf, dn, legacy / 'fig5_ribbon_crossfire_and_post_router_gqa.png')
        coaxial = full['coaxial_l15_metrics']
        rails = assess_rails(manifest, deployed_guard, coaxial, sil, machines)
        receipt = dict(rails=rails, **machines, provenance=provenance, crossfire=cf, silence=sil, shadowing=shd,
                       core_cv_diagnostics=cv_diags[-1], coaxial=coaxial, bf16_guard=deployed_guard,
                       sibling_pair_whitening=dict(core_cv=core_cv['sibling_pair_whitening'],
                                                   full_corpus=full['sibling_pair_whitening']),
                       supplemental_guard_layers=sorted(set(synthetic) - set(tensors)),
                       diagnostics_scope=dict(silence='odd worlds, published full-fit weights (not CV)',
                                              crossfire='odd worlds, full-fit fused weights (not CV)' if stage else 'odd worlds, even-fit core'),
                       legacy_json_control_rendered=legacy_control,
                       limitations=['No upstream min-eyelid cosine metric; not a measured zero.',
                                    'Machine-1 retention is a calibration replay measurement, not a guarantee on arbitrary inputs.',
                                    'Machine grazing counts use synthetic calibration wires, not held-out worlds.'])
        write_json(out / 'xray_summary.json', _report_values(receipt))
        if rails['failures']:
            raise RuntimeError(f"{rung}: {rails['failures']} (see {out}/xray_summary.json)")
        write_json(path, manifest, compact=True)
        print(f'[{rung}] {path} ({deployed_guard["total_columns_checked"]} bf16 columns)', flush=True)


if __name__ == '__main__':
    main()
