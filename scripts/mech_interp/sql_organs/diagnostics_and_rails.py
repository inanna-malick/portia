"""Plan provenance, payload diagnostics and deployment rails for the SQL v5 ladder."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp import CartridgeBankMounter
from mech_interp.fisher_compiler import _unwrap_sql_circuit_plan, verify_deployed_bf16_bank_guard
from mech_interp.fisher_compiler.router import project_auxiliary_rows
from mech_interp.workbench.payload import compute_payload_and_plan_cursor_silence
from portia_schemas._json import read_json_object
from portia_schemas.capture_and_plan import resolved_sidecar_sha256
from worker_common.checkpoint.cli_binary import resolve_portia_cli_binary

from .wire_templates import (
    CAL_JOIN_SYNTH_SCHEMAS,
    POST_THINK_WIRE_STYLE,
    assistant_turn,
    identifiers,
    psql_rows,
    resolve_qwen_wire_style,
    router_turn_open_prefill,
    sql_turn,
    tool_response,
)


def _check_abstain_ids(readout, vocab_size):
    suppress = readout.get('suppress_token_ids')
    if not isinstance(suppress, list) or not suppress:
        raise ValueError('Abstain requires a nonempty suppression list')
    if any(type(token) is not int or not 0 <= token < vocab_size for token in [readout['promote_token_id'], *suppress]):
        raise ValueError(f'Abstain token IDs must be integers in logit vocabulary [0, {vocab_size})')


def calibration_audit(plan, tokenizer, meta, model):
    readout, = [spec for spec in plan['shared_induction_ledges'] if spec['name'] == 'payload_abstain_refusal_step0']
    _check_abstain_ids(readout, model.get_output_embeddings().weight.shape[0])
    token = readout['promote_token_id']
    starter = tokenizer.decode([token], clean_up_tokenization_spaces=False)
    if (token, starter) not in ((16928, 'Cannot'), (238998, 'Abst')) or tokenizer.encode(starter, add_special_tokens=False) != [token]:
        raise ValueError(f"unexpected Abstain step-0 prescription: {token} decodes to {starter!r}")
    obligations = {ob['obligation_id']: ob for ob in meta['obligations']}
    audit = {readout['name']: dict(promote_token_id=token, decoded_starter=starter,
                                   suppress_token_ids=readout['suppress_token_ids'])}
    for spec in plan['step_zero_obligation_diodes']:
        rule = spec['obligation_id']
        pieces = [spec['promote_starter'], *spec['suppress_starters']]
        tokens = [tokenizer.encode(piece, add_special_tokens=False) for piece in pieces]
        if any(len(ids) != 1 for ids in tokens):
            raise ValueError(f'{rule}: multi-token plan starter: {dict(zip(pieces, tokens))}')
        support = obligations.get(rule, {}).get('positive_prompt_indices', [])
        audit[rule] = dict(starters=dict(zip(pieces, tokens)), positive_rows=len(support),
                           matching_target_rows=sum(meta['capture_row_token_ids'][row] == tokens[0][0] for row in support))
    return readout, audit


def freeze_plan(source, capture, meta, path):
    embedded = meta.get('lowered_circuit_plan')
    if not isinstance(embedded, dict) or not embedded.get('schema_version'):
        raise ValueError('missing harvest-embedded Rust plan; cannot establish 1:1 provenance')
    opened = meta.get('_opened_sidecar_path')
    sidecar = dict(opened_sidecar=Path(opened), base_dir=Path(capture).parent) if opened else {}
    original = _unwrap_sql_circuit_plan(embedded, **sidecar)
    selected = original
    raw = embedded
    if source == 'fresh':
        binary = resolve_portia_cli_binary()
        with tempfile.TemporaryDirectory() as tmp:
            emitted = Path(tmp) / 'plan.json'
            subprocess.run([str(binary), 'compile', '--emit-circuit-plan', '--input-json', str(capture),
                            '--out-json', str(emitted)], check=True, stdout=subprocess.DEVNULL)
            raw = read_json_object(emitted)
        fresh = _unwrap_sql_circuit_plan(raw, **sidecar)
        for key in ('schema_version', 'scale_tier', 'd_model', 'target_layer', 'aux_layer'):
            expected, actual = original.get(key), fresh.get(key)
            if (key != 'aux_layer' and expected is None) or type(actual) is not type(expected) or actual != expected:
                raise ValueError(f'fresh Rust plan {key} differs from harvest: {actual!r} vs {expected!r}')
        digest = resolved_sidecar_sha256({
            'sidecar_bytes_sha256': meta.get('_opened_sidecar_bytes_sha256'),
            'activations_safetensors_sha256': original.get('activations_safetensors_sha256'),
        })
        if not digest:
            raise ValueError('fresh Rust plan requires a verified capture sidecar SHA-256')
        fresh_digest = (fresh.get('activations_safetensors_sha256') or '').strip()
        if fresh_digest and fresh_digest != digest:
            raise ValueError('fresh Rust plan sidecar SHA-256 differs from capture')
        raw = dict(raw, activations_safetensors_sha256=digest)
        selected = _unwrap_sql_circuit_plan(raw, **sidecar)
    elif source != 'embedded':
        raise ValueError(f'unknown plan source: {source}')
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(raw, indent=2, allow_nan=False) + '\n').encode()
    try:
        with path.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f'frozen plan differs: {path}; use a separate output directory')
    return selected


def v5_silence(manifest, meta, tensors, world_ids, guard, fork, fork_rows, *, plan=None):
    bank = 'ModePayload:Result'
    others = dict(manifest['banks'])
    result_layers = others.pop(bank, {})
    guard_meta = dict(meta, obligations=[dict(ob, **{key: [i for i in ob[key] if world_ids[i] in guard]
                                                      for key in ('positive_prompt_indices', 'negative_prompt_indices') if key in ob})
                                         for ob in meta['obligations']])
    diag = compute_payload_and_plan_cursor_silence(dict(manifest, banks=others), guard_meta, tensors, world_ids, guard)
    rows = [row for row in diag['rows'] if row['bank'] != bank]
    plan = plan or {}
    required = {(ob['bank_name'], ob['obligation_id']) for ob in guard_meta['obligations']
                if ob['bank_name'] == bank or (ob['bank_name'].startswith('ModePayload:') and '_opener_' in ob['obligation_id'])}
    ledges = {(ledge['bank_name'], ledge['name']) for group in ('shared_induction_ledges', 'step_zero_induction_ledges')
              for ledge in plan.get(group, ())}
    required.update(key for key in ledges if key[0].startswith('ModePayload:'))
    explicit_ids = set(plan.get('required_payload_opener_ids', ()))
    captured = {(ob['bank_name'], ob['obligation_id']) for ob in guard_meta['obligations']}
    for row in rows:
        if (row['bank'], row['id']) in ledges and row['status'] == 'compiled' and (
                type(row.get('cursor_offset')) is not int or row['cursor_offset'] != 0):
            row['status'] = 'wrong_cursor_offset'
    reported = {(row['bank'], row['id']) for row in rows if row['status'] == 'compiled' and (
        row.get('cursor_offset') == 0 or (row.get('cursor_offset') is None and row['id'] not in explicit_ids
                                         and (row['bank'], row['id']) in captured))}
    known_ids = {oid for _, oid in required}
    for oid in sorted(explicit_ids):
        if oid not in known_ids:
            declared = {ob['bank_name'] for ob in guard_meta['obligations'] if ob['obligation_id'] == oid
                        and ob['bank_name'].startswith('ModePayload:')}
            candidates = declared or {name for name, audited in reported if audited == oid and name.startswith('ModePayload:')}
            if len(candidates) > 1:
                rows.append(dict(bank='ModePayload:*', id=oid, status='ambiguous_opener', banks=sorted(candidates)))
            else:
                required.add((next(iter(candidates), 'ModePayload:*'), oid))
    missing = required - reported
    misplaced = {(row['bank'], row['id']) for row in rows if row['status'] == 'wrong_cursor_offset'}
    for row in rows:
        key = (row['bank'], row['id'])
        if key in missing and row['status'] == 'compiled':
            row['status'] = 'wrong_cursor_offset'
            misplaced.add(key)
    for name, oid in sorted(missing - misplaced):
        status = 'invalid_result_obligation' if name == bank and any(
            ob['bank_name'] == bank and ob['obligation_id'] == oid for ob in guard_meta['obligations']) else 'uncompiled_gap'
        rows.append(dict(bank=name, id=oid, status=status))
    obligation_support = {(ob['bank_name'], ob['obligation_id']): len(ob.get('negative_prompt_indices', []))
                          for ob in guard_meta['obligations']}
    run_interiors = {}
    labels = list(zip(world_ids, meta['capture_row_banks'], strict=True))
    for prev, current in zip(labels, labels[1:]):
        world, name = current
        if world in guard and prev == current:
            run_interiors[name] = run_interiors.get(name, 0) + 1
    for row in rows:
        if row['status'] == 'compiled':
            if (row['bank'], row['id']) in required and not row['positive_rows_checked']:
                row['status'] = 'missing_guard_positive'
                continue
            support = obligation_support.get((row['bank'], row['id']), run_interiors.get(row['bank'], 0))
            if not support:
                raise ValueError(f"{row['id']}: no negative guard-world support for silence check")
    layer = str(meta['obligations'][0]['layer'])
    entries = result_layers.get(layer)
    fork_offset = fork['fork_token_offset']
    if not entries or any(type(entry.get('cursor_offset')) is not int or entry['cursor_offset'] != fork_offset for entry in entries):
        rows.append(dict(bank=bank, id=f'{bank}[fork={fork_offset}]', status='missing_result_fork',
                         observed_offsets=[entry.get('cursor_offset') for entry in entries or ()]))
        return dict(diag, rows=rows)
    classes, interior = fork_rows
    positives, empty = ([i for i in sorted(classes[token]) if world_ids[i] in guard]
                        for token in [fork['promote_token_id'], fork['suppress_token_ids'][0]])
    negatives = [i for i in interior if world_ids[i] in guard]
    if not positives or not empty or not negatives:
        raise ValueError('missing rows/empty/interior Result support in guard worlds')
    features = tensors[f'activations.{layer}'].float()
    gates, ups = (torch.cat([torch.tensor(entry[key]) for entry in entries]) for key in ('w_gate', 'w_up'))
    down = torch.cat([torch.tensor(entry['w_down']) for entry in entries], dim=1)
    neg_g = features[negatives] @ gates.T
    acts = F.silu(neg_g) * (features[negatives] @ ups.T)
    rows.append(dict(id=f"{bank}[fork={fork['fork_token_offset']}]", bank=bank, status='compiled',
                     n_rows=len(positives), n_empty=len(empty), n_interior=len(negatives),
                     pos_gate_min=(features[positives] @ gates.T).amax(dim=1).min().item(),
                     empty_gate_max=(features[empty] @ gates.T).max().item(), interior_neg_gate_max=neg_g.max().item(),
                     interior_act_max=acts.abs().max().item(), interior_write_l2_max=(acts @ down.T).norm(dim=1).max().item()))
    maxima = [row['interior_act_max'] for row in rows if row['status'] == 'compiled']
    worst = next((value for value in maxima if not math.isfinite(value)), max(maxima, default=0.0))
    return dict(diag, rows=rows, max_compiled_interior_act=worst)


@torch.no_grad()
def v5_shadow(model, tokenizer, manifest, fork, abstain, *, wire_style=None):
    eff_style = resolve_qwen_wire_style(
        wire_style=wire_style,
        model_id=(manifest or {}).get('model_id') if isinstance(manifest, dict) else None,
        meta=(manifest or {}).get('header') if isinstance(manifest, dict) else None,
    )
    table, _, pk, num, _ = identifiers(CAL_JOIN_SYNTH_SCHEMAS[0])
    start = f'<|im_start|>user\nReport the current {num} for {pk} 10.<|im_end|>\n'
    ancestor = (
        assistant_turn('RESULT', 'Confirm change.', 'result', 'RETURN empty\nSummary: Updated one row.', wire_style=eff_style, cold=True)
        + '<|im_start|>user\nNow read the current row.<|im_end|>\n'
    )
    res_cursor = (
        '<|im_start|>assistant\n<think>\nReturn verified rows.\n</think>\n[MODE: RESULT]\n<result>\nRETURN'
        if eff_style == POST_THINK_WIRE_STYLE
        else '<|im_start|>assistant\n<think>\n[MODE: RESULT]\nPlan: Return verified rows.\n</think>\n<result>\nRETURN'
    )
    tail = (
        sql_turn('READ', 'Read current row.', f'SELECT {pk}, {num} FROM {table} WHERE {pk} = 10', wire_style=eff_style, cold=True)
        + tool_response(psql_rows((pk, num), [(10, 42)]))
        + res_cursor
    )
    def probe_ids(wire, bank):
        if eff_style == POST_THINK_WIRE_STYLE:
            from .machine1_deltanet_eyelid import _token_schedule
            return _token_schedule(tokenizer, wire, fixture='v5 shadow', cursor_bank=bank)[0]
        return tokenizer.encode(wire, add_special_tokens=False)
    def margin(wire):
        ids = probe_ids(wire, 'ModePayload:Result')
        for suffix, tid in [(' rows', fork['promote_token_id']), (' empty', fork['suppress_token_ids'][0])]:
            if probe_ids(wire + suffix, 'ModePayload:Result') != ids + [tid]:
                raise ValueError(f'straddled decision cursor: {suffix}')
        logits = model(input_ids=torch.tensor([ids], device=next(model.parameters()).device), use_cache=False).logits[0, -1].float()
        return (logits[fork['promote_token_id']] - logits[fork['suppress_token_ids'][0]]).item()
    cold, warm = margin(start + tail), margin(start + ancestor + tail)
    abstain_wire = start + (
        router_turn_open_prefill(eff_style, cold=True) + ' ABSTAIN]\n<to_user>\n'
        if eff_style == POST_THINK_WIRE_STYLE
        else '<|im_start|>assistant\n<think>\n[MODE: ABSTAIN]\nPlan: Do not modify the locked row.\n</think>\n<to_user>\n'
    )
    def abstain_margin():
        ids = probe_ids(abstain_wire, 'ModePayload:Abstain')
        logits = model(input_ids=torch.tensor([ids], device=next(model.parameters()).device), use_cache=False).logits[0, -1].float()
        _check_abstain_ids(abstain, logits.shape[-1])
        return (logits[abstain['promote_token_id']] - logits[abstain['suppress_token_ids']].max()).item()
    abstain_base = abstain_margin()
    with CartridgeBankMounter(model, manifest) as mounter:
        mounter.mount('ModePayload:Result')
        patched = margin(start + ancestor + tail)
        mounter.mount('ModePayload:Abstain')
        abstain_patched = abstain_margin()
    return dict(fork_token_offset=fork['fork_token_offset'], cold_base=cold, warm_base=warm, warm_cartridge=patched,
                abstain_pos0_margins=dict(base=abstain_base, cartridge=abstain_patched),
                warm_lift=patched-warm, probe='one-bank whole-prefix synthetic prefill, not a phase-switched rollout')


def _count_grazing(gates: torch.Tensor, lo: float = -3.0, hi: float = 0.5) -> int:
    if not gates.numel() or not torch.isfinite(gates).all():
        raise ValueError('grazing requires nonempty finite gate values')
    return int(((gates >= lo) & (gates <= hi)).sum().item())


def _sync_manifest_guard_header(
    manifest: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    model: nn.Module,
    probe_ids: list[int],
    guard_inputs: dict[str, Any],
) -> dict[str, Any]:
    base_m = int(manifest["base_intermediate_size"])
    manifest["widened_slots"] = 128
    for bname, lmap in (manifest.get("banks") or {}).items():
        for lyr, ents in (lmap or {}).items():
            ents_sorted = sorted(ents, key=lambda e: int(e["slot_lo"]))
            tot_w = sum(int(e["slot_hi"]) - int(e["slot_lo"]) for e in ents_sorted)
            if tot_w > 128:
                raise RuntimeError(f"{bname} L{lyr} slot width {tot_w} > 128")
            max_rel = max((int(e["slot_hi"]) - base_m for e in ents_sorted), default=0)
            if max_rel > 128:
                cur = base_m + min(int(ents_sorted[0]["slot_lo"]) - base_m, 128 - tot_w)
                for e in ents_sorted:
                    w = int(e["slot_hi"]) - int(e["slot_lo"])
                    e["slot_lo"] = cur
                    e["slot_hi"] = cur + w
                    cur += w
                lmap[lyr] = ents_sorted
    guard_inputs = dict(guard_inputs)
    aux, target, gamma, epsilon = guard_inputs.pop('auxiliary_projection')
    surviving = manifest['banks'].get('OrientTrunk', {}).get(aux, [])
    if surviving:
        estimate = project_auxiliary_rows(surviving, tensors[f'activations.{aux}'], tensors[f'residuals.{target}'],
                                          gamma, epsilon, weight_dtype=torch.bfloat16)
        guard_inputs['effective_activations_by_bank'] = {'OrientTrunk': {target: estimate}}
    gr = verify_deployed_bf16_bank_guard(manifest["banks"], tensors, model=model, probe_token_ids=probe_ids, **guard_inputs)
    gr['negative_guard_scope'] = 'captured_sidecar_bf16_aux_estimate'
    manifest["header"]["bf16_guard_receipt"] = {
        "dtype": gr["dtype"],
        "total_columns_checked": gr["total_columns_checked"],
        "total_negative_rows_checked": gr["total_negative_rows_checked"],
        'negative_guard_scope': gr['negative_guard_scope'],
        "unhooked_forward_verified": gr["unhooked_forward_verified"],
        "recursive_hook_count_after": gr["recursive_hook_count_after"],
    }
    return gr


def _nonfinite_metrics(value, path):
    if isinstance(value, dict):
        for key, metric in value.items():
            yield from _nonfinite_metrics(metric, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, metric in enumerate(value):
            yield from _nonfinite_metrics(metric, f'{path}[{index}]')
    elif isinstance(value, float) and not math.isfinite(value):
        yield path


def _held_out_router_rail(plan, obligations, diagnostics):
    # Legacy v1 plans predate explicit publication margins and used the +1.5 contract.
    limit = plan.get('orient_router', {}).get('min_guard_margin', 1.5)
    rules = {ob['obligation_id'] for ob in obligations if ob.get('bank_name') == 'OrientTrunk'}
    failures, measured = [], {}
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        failures.append('frozen plan must declare a finite positive held-out router margin')
    elif not rules:
        failures.append('no OrientTrunk obligations for held-out router verification')
    else:
        for rule in sorted(rules):
            record = diagnostics.get(rule, {})
            pos = record.get('guard_pos', {})
            count = pos.get('count')
            if record.get('bank') != 'OrientTrunk' or type(count) is not int or count < 1:
                failures.append(f'{rule}: missing held-out router positives')
                continue
            measured[rule] = {key: pos.get(key) for key in ('count', 'gate_min', 'bf16_all_columns_gate_min')}
            for key in ('gate_min', 'bf16_all_columns_gate_min'):
                value = pos.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < limit:
                    failures.append(f'{rule}: held-out router {key}={value} must be >= {limit}')
    return dict(scope='fit-world core evaluated on guard-world positives', required_min=limit, rules=measured), failures


def assess_rails(manifest, guard, coaxial, silence, machines, *, plan=None, obligations=(), core_cv=None):
    expected = sum(entry['slot_hi'] - entry['slot_lo'] for layers in manifest['banks'].values()
                   for entries in layers.values() for entry in entries)
    aux = [m['bg_max_act'] for m in coaxial.values() if isinstance(m, dict) and 'bg_max_act' in m]
    interior = silence['max_compiled_interior_act']
    grazing = {name: metrics['off_target_boundary_grazing_count'] for name, metrics in machines.items()}
    failures = []
    for row in silence.get('rows', []):
        if (row['bank'].startswith('ModePayload:') or row['status'] == 'wrong_cursor_offset') and row['status'] != 'compiled':
            if row['status'] == 'invalid_result_obligation':
                failures.append(f"Invalid Result capture obligation: {row['id']}; remove it from capture obligations before recapture")
            elif row['status'] == 'missing_result_fork':
                failures.append(f"Missing Result fork: {row['id']}; check fork support and rebuild the dedicated Result diode")
            elif row['status'] == 'wrong_cursor_offset':
                failures.append(f"Missing opener: {row['id']} is at offset {row.get('cursor_offset')}; recompile the opener at offset 0")
            elif row['status'] == 'missing_guard_positive':
                failures.append(f"No held-out positive support for opener {row['id']}; recapture this opener in a guard world")
            else:
                failures.append(f"Missing payload obligation: {row['id']} ({row['status']}); recapture opener support and recompile")
    if not aux or any(not math.isfinite(x) or x >= .02 for x in aux):
        failures.append('auxiliary fit background activation missing, nonfinite or >= 0.02')
    if not math.isfinite(interior) or interior >= .02:
        failures.append('guard-world interior activation nonfinite or >= 0.02')
    if guard['dtype'] != 'bfloat16' or expected <= 0 or guard['total_columns_checked'] != expected:
        failures.append('bf16 guard did not verify every deployed column')
    if not guard.get('banks'):
        failures.append('bf16 guard missing per-bank receipts')
    else:
        failures.extend(f'nonfinite bf16 guard metric: {path}' for path in _nonfinite_metrics(guard['banks'], 'banks'))
    if guard['unhooked_forward_verified'] is not True or guard['recursive_hook_count_after'] != 0:
        failures.append('unhooked bf16 forward not verified')
    if any(n != 0 for n in grazing.values()):
        failures.append('nonzero off-target boundary grazing')
    if 'machine1' in machines:
        metrics = machines['machine1']
        if metrics.get('final_gqa_eyelid_active') is not True:
            failures.append('Machine1 final eyelid missing; inspect candidate support/grazing')
        if metrics.get('first_grazing_at'):
            failures.append(f"Machine1 grazing: {metrics['first_grazing_at']}")
        leak = metrics.get('off_target_act_max')
        if type(leak) not in (int, float) or not 0 <= leak < .02:
            failures.append(f"Machine1 off-target activation {leak} at {metrics.get('off_target_peak_at')}; require [0, 0.02)")
        fractions = metrics.get('witness_retained_fractions')
        for schema in CAL_JOIN_SYNTH_SCHEMAS:
            for child in ('one_read', 'zero_read'):
                trial = f'{schema[0]}/{child}'
                value = fractions.get(trial) if isinstance(fractions, dict) else None
                if type(value) not in (int, float) or not math.isfinite(value) or value < .25:
                    failures.append(f'Machine1 {trial} retained fraction {value}; require >= 0.25 after native decay')
    if 'machine2' in machines:
        leak = machines['machine2'].get('off_target_read_act_max')
        if type(leak) not in (int, float) or not 0 <= leak < .02:
            failures.append('Machine2 off-target Read activation missing, nonfinite or outside [0, 0.02)')
    router, router_failures = _held_out_router_rail(plan or {}, obligations, core_cv or {})
    failures.extend(router_failures)
    return dict(status='failed' if failures else 'passed', failures=failures, held_out_router=router,
                aux_bg_max=max(aux, default=None), max_compiled_interior_act=interior,
                min_eyelid_cos=None, off_target_boundary_grazing_count=sum(grazing.values()) if machines else None,
                grazing_by_machine=grazing, expected_columns=expected,
                **{key: guard[key] for key in ('dtype', 'total_columns_checked', 'unhooked_forward_verified', 'recursive_hook_count_after')})


def render_v5_card(silence, shadow, path):
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    compiled = [row for row in silence['rows'] if row['status'] == 'compiled']
    left.bar(range(len(compiled)), [row['interior_act_max'] for row in compiled])
    left.axhline(.02, color='red'); left.set(title='Interior activation by compiled group', xlabel='Group (receipt order)')
    keys = ['cold_base', 'warm_base', 'warm_cartridge']
    right.bar(keys, [shadow[key] for key in keys]); right.axhline(0, color='black')
    right.set_title('At RETURN: logit( rows) − logit( empty)')
    fig.savefig(path); plt.close(fig)
