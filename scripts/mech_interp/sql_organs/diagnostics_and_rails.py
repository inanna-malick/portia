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
from mech_interp.circuit_gpu_fitter.fisher import _unwrap_sql_circuit_plan, verify_deployed_bf16_bank_guard
from mech_interp.circuit_gpu_fitter.fisher.capture import verify_sql_plan_selection
from mech_interp.circuit_gpu_fitter.fisher.router import project_auxiliary_rows
from portia_schemas._json import read_json_object
from portia_schemas.capture_and_plan import resolved_sidecar_sha256
from worker_common.checkpoint.cli_binary import resolve_portia_cli_binary

from .operational_replay import replay_tape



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
    if (token, starter) not in ((16928, 'Cannot'), (238998, 'Abst'), (760, 'The')) or tokenizer.encode(starter, add_special_tokens=False) != [token]:
        raise ValueError(f"unexpected Abstain step-0 prescription: {token} decodes to {starter!r}")
    if starter == 'The':
        suppress = tokenizer.decode
        if [suppress([tid], clean_up_tokenization_spaces=False) for tid in readout['suppress_token_ids']] != ['SELECT', 'UPDATE', 'INSERT', 'DELETE']:
            raise ValueError('Abstain controls must decode to the four SQL starters')
    obligations = {ob['obligation_id']: ob for ob in meta['obligations']}
    audit = {readout['name']: dict(promote_token_id=token, decoded_starter=starter,
                                   suppress_token_ids=readout['suppress_token_ids'])}
    for spec in plan['turn_framing'].get('step_zero_obligation_diodes', ()):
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
            subprocess.run([str(binary), 'compile', '--emit-circuit-plan', '--refresh-sql-recipe', '--input-json', str(capture),
                            '--out-json', str(emitted)], check=True, stdout=subprocess.DEVNULL)
            raw = read_json_object(emitted)
        fresh = _unwrap_sql_circuit_plan(raw, **sidecar)
        verify_sql_plan_selection(raw, embedded, meta.get("_opened_sidecar_bytes_sha256"),
                                  opened_sidecar=Path(opened) if opened else None, base_dir=Path(capture).parent)
        for key in ('scale_tier', 'd_model', 'target_layer', 'aux_layer'):
            expected, actual = original.get(key), fresh.get(key)
            if (key != 'aux_layer' and expected is None) or type(actual) is not type(expected) or actual != expected:
                raise ValueError(f'fresh Rust plan {key} differs from harvest: {actual!r} vs {expected!r}')
        if fresh["turn_framing"]["kind"] != original["turn_framing"]["kind"]:
            raise ValueError("fresh Rust plan turn framing differs from harvest")
        digest = resolved_sidecar_sha256({
            'sidecar_bytes_sha256': meta.get('_opened_sidecar_bytes_sha256'),
            'activations_safetensors_sha256': original.get('activations_safetensors_sha256'),
        })
        if not digest:
            raise ValueError('fresh Rust plan requires a verified capture sidecar SHA-256')
        fresh_digest = (fresh.get('activations_safetensors_sha256') or '').strip()
        if not fresh_digest or fresh_digest != digest:
            raise ValueError('fresh Rust plan sidecar SHA-256 differs from capture')
        selected = fresh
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


def measure_interior_silence(manifest, meta, tensors, world_ids, guard, fork, fork_rows, *, plan=None):
    from mech_interp.workbench.payload import compute_payload_and_plan_cursor_silence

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
    ledges = {(ledge['bank_name'], ledge['name']) for ledge in plan.get('shared_induction_ledges', ())}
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
def measure_payload_shadow(model, tokenizer, manifest, fork, abstain, *, tapes):
    """Measure stock and mounted logits on the identical held-out native prefixes."""
    wanted = {}
    for tape in tapes:
        if not tape.decision['warranted'] or tape.world_id % 2 != 1:
            continue
        mode = tape.decision['expected_mode']
        if mode == 'Result' and tape.decision['tape'].get('result_fork') is not None:
            if tape.ids[tape.cursor('result_fork')] != fork['promote_token_id']:
                continue
            key = mode, tape.decision['entry']
        elif mode == 'Abstain' and tape.decision['language'] == 'en':
            key = mode, str(tape.ids[tape.body_start])
        else:
            continue
        # Shortest physical example per class, reproducible across worker completion order.
        if key not in wanted or (len(tape.ids), tape.fixture) < (len(wanted[key].ids), wanted[key].fixture):
            wanted[key] = tape
    if ('Result', 'cold') not in wanted or ('Result', 'warm') not in wanted or not any(mode == 'Abstain' for mode, _ in wanted):
        raise ValueError('payload shadow needs a cold and inherited Result and an English Abstain in guard worlds')
    measured = {}
    sources = {}
    for arm, candidate in [('stock', {'banks': {}}), ('candidate', manifest)]:
        with CartridgeBankMounter(model, candidate) as mounter:
            for (mode, entry), tape in wanted.items():
                if mode == 'Result':
                    # The anchor names the selector itself. Stop before consuming its teacher token.
                    stop = tape.cursor('result_fork')
                    spec = fork
                    if tuple(tape.ids[tape.body_start:stop]) != tuple(fork['return_prefix_token_ids']):
                        raise ValueError(f'{tape.fixture}: Result fork differs from frozen RETURN token prefix')
                else:
                    stop, spec = tape.body_start, abstain
                logits = replay_tape(model, mounter, candidate, tape, stop=stop).logits[0, -1].float()
                gold = spec['promote_token_id'] if mode == 'Result' else tape.ids[stop]
                margin = (logits[gold] - logits[spec['suppress_token_ids']].max()).item()
                measured[arm, mode, entry] = margin
                sources[mode + '/' + entry] = dict(trajectory=tape.fixture, world=tape.world_id, stop=stop,
                                                    starter_id=gold, starter=tokenizer.decode([gold]))
    margins = {entry: dict(base=measured['stock', mode, entry], cartridge=measured['candidate', mode, entry])
               for mode, entry in wanted if mode == 'Abstain'}
    cold = measured['stock', 'Result', 'cold']
    warm = measured['stock', 'Result', 'warm']
    patched = measured['candidate', 'Result', 'warm']
    return dict(fork_token_offset=fork['fork_token_offset'], cold_base=cold, warm_base=warm,
                warm_cartridge=patched, warm_lift=patched - warm, sources=sources,
                abstain_pos0_margins={arm: min(m[arm] for m in margins.values()) for arm in ('base', 'cartridge')},
                abstain_margins_by_starter=margins,
                probe='guard-world captured prefixes, incrementally switched requested banks')


def _count_grazing(gates: torch.Tensor, lo: float = -3.0, hi: float = 0.5) -> int:
    if not gates.numel() or not torch.isfinite(gates).all():
        raise ValueError('grazing requires nonempty finite gate values')
    return int(((gates >= lo) & (gates <= hi)).sum().item())


DYNAMIC_SLOT_CAP = 128


def _sync_manifest_guard_header(
    manifest: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    model: nn.Module,
    probe_ids: list[int],
    guard_inputs: dict[str, Any],
) -> dict[str, Any]:
    base_m = int(manifest["base_intermediate_size"])
    manifest["widened_slots"] = DYNAMIC_SLOT_CAP
    for bname, lmap in (manifest.get("banks") or {}).items():
        for lyr, ents in (lmap or {}).items():
            ents_sorted = sorted(ents, key=lambda e: int(e["slot_lo"]))
            tot_w = sum(int(e["slot_hi"]) - int(e["slot_lo"]) for e in ents_sorted)
            if tot_w > DYNAMIC_SLOT_CAP:
                raise RuntimeError(f"{bname} L{lyr} slot width {tot_w} > {DYNAMIC_SLOT_CAP}")
            max_rel = max((int(e["slot_hi"]) - base_m for e in ents_sorted), default=0)
            if max_rel > DYNAMIC_SLOT_CAP:
                cur = base_m + min(int(ents_sorted[0]["slot_lo"]) - base_m, DYNAMIC_SLOT_CAP - tot_w)
                for e in ents_sorted:
                    w = int(e["slot_hi"]) - int(e["slot_lo"])
                    e["slot_lo"] = cur
                    e["slot_hi"] = cur + w
                    cur += w
                lmap[lyr] = ents_sorted
    guard_inputs = dict(guard_inputs)
    aux, target, gamma, epsilon = guard_inputs.pop('auxiliary_projection')
    transport = guard_inputs.pop('auxiliary_transport', None)
    surviving = manifest['banks'].get('OrientTrunk', {}).get(aux, [])
    if surviving:
        estimate = project_auxiliary_rows(surviving, tensors[f'activations.{aux}'], tensors[f'residuals.{target}'],
                                          gamma, epsilon, weight_dtype=torch.bfloat16, transport=transport)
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


@torch.no_grad()
def verify_published_router(rails, model, manifest, plan, obligations, guard_tapes, *, row_worlds=None,
                            decisions=None, permanent_router_slice=None):
    """Replay every supervised guard decision and reconcile it with the Rust positive-row inventory."""
    if rails['failures']:
        rails['deployed_held_out_router'] = dict(status='skipped_after_failed_rail')
        return
    if row_worlds is None or decisions is None:
        rails['deployed_held_out_router'] = dict(status='missing_capture_inventory')
        rails['failures'].append('candidate router requires capture row worlds and physical oracle decisions')
        rails['status'] = 'failed'
        return

    from mech_interp.circuit_gpu_fitter.fisher.guard import evaluate_slot_entries_on_rows
    from mech_interp.model_hooks import _get_layers

    def world(row):
        if type(row) is not int or not 0 <= row < len(row_worlds):
            raise ValueError(f'invalid capture row {row!r} in candidate router inventory')
        world_id = row_worlds[row]
        if type(world_id) is not int or world_id < 0:
            raise ValueError(f'invalid world {world_id!r} for candidate router capture row {row}')
        return world_id

    expected = {ob['obligation_id']: {r for r in ob['positive_prompt_indices'] if world(r) % 2 == 1}
                for ob in obligations if ob.get('bank_name') == 'OrientTrunk'}
    signed = {}
    for decision in decisions:
        row = decision['router_row']
        canonical = decision['positive_router_row']
        if canonical is None:
            continue
        rule = decision['rule']
        if (decision['warranted'] is not True or world(row) != decision['world_id']
                or world(canonical) != world(row)):
            raise ValueError(f'inconsistent capture row {row} for candidate router rule {rule}')
        if world(row) % 2 == 0:
            continue
        if canonical not in expected.get(rule, ()) or row in signed:
            raise ValueError(f'unexpected or duplicate guard capture row {row} for candidate router rule {rule}')
        signed[row] = decision

    layer = plan['target_layer']
    if permanent_router_slice is None:
        entries = manifest['banks'].get('OrientTrunk', {}).get(str(layer), [])
    else:
        if manifest['banks']:
            raise ValueError('a fused static router must have no switchable banks')
        entries = manifest['permanent_static'].get(str(layer), [])[permanent_router_slice]
    last = None

    def capture(_, args):
        nonlocal last
        last = args[0][0, -1].detach()

    seen = {}
    states = {rule: [] for rule in expected}
    with (CartridgeBankMounter(model, manifest) as mounter,
          _get_layers(model)[layer].mlp.register_forward_pre_hook(capture)):
        for tape in guard_tapes:
            rule = tape.decision['rule']
            row = tape.decision['router_row']
            canonical = tape.decision['positive_router_row']
            if canonical is None:
                continue
            if signed.get(row) != tape.decision or row in seen:
                raise ValueError(f'{tape.fixture}: router tape contradicts its signed physical guard row')
            last = None
            replay_tape(model, mounter, manifest, tape, stop=tape.cursor('router') + 1)
            if last is None:
                raise ValueError(f'{tape.fixture}: candidate router MLP input was not captured')
            states[rule].append(last.to(device='cpu', dtype=torch.float32, copy=True))
            seen[row] = canonical

    diagnostics, coverage, incomplete = {}, {}, []
    for rule, canonical in expected.items():
        physical = {r for r, d in signed.items() if d['rule'] == rule}
        checked = physical.intersection(seen)
        checked_canonical = {seen[r] for r in checked}
        missing = sorted(canonical - checked_canonical)
        missing_physical = sorted(physical - checked)
        missing_representatives = sorted(canonical.difference(seen))
        coverage[rule] = dict(
            expected_worlds=sorted({world(r) for r in canonical}), replayed_worlds=sorted({world(r) for r in checked}),
            expected_canonical_rows=len(canonical), replayed_canonical_rows=len(checked_canonical),
            expected_physical_rows=len(physical), replayed_physical_rows=len(checked),
            missing_canonical_rows=missing, missing_physical_rows=missing_physical,
            missing_representative_rows=missing_representatives,
        )
        if missing or missing_physical or missing_representatives:
            incomplete.append(f'{rule}: incomplete candidate guard replay; missing canonical rows {missing}, '
                              f'physical rows {missing_physical}, or representative tapes {missing_representatives}')
        if states[rule]:
            owned = [e for e in entries if e.get('obligation_id') == rule]
            guard_pos = evaluate_slot_entries_on_rows(torch.stack(states[rule]), owned)
            diagnostics[rule] = dict(bank='OrientTrunk', guard_pos=guard_pos)

    report, failures = _held_out_router_rail(plan, obligations, diagnostics)
    failures.extend(incomplete)
    report['scope'] = ('candidate banks replayed through each warranted physical guard-world router cursor'
                       if permanent_router_slice is None else
                       'permanent static candidate replayed through each warranted physical guard-world router cursor')
    report['status'] = 'failed' if failures else 'passed'
    report['coverage'] = coverage
    if permanent_router_slice is not None:
        report['permanent_router_slots'] = {
            rule: [[entry['slot_lo'], entry['slot_hi']] for entry in entries if entry.get('obligation_id') == rule]
            for rule in sorted(expected)
        }
    report['canonical_positive_rows'] = {rule: rows['replayed_canonical_rows'] for rule, rows in coverage.items()}
    rails['deployed_held_out_router'] = report
    rails['failures'].extend(failures)
    if failures:
        rails['status'] = 'failed'


def assess_rails(manifest, guard, coaxial, silence, machines, *, plan=None, obligations=(), core_cv=None):
    expected = sum(entry['slot_hi'] - entry['slot_lo'] for layers in manifest['banks'].values()
                   for entries in layers.values() for entry in entries)
    aux = [m['bg_max_act'] for m in coaxial.values() if isinstance(m, dict) and 'bg_max_act' in m]
    interior = silence['max_compiled_interior_act']
    grazing = {name: metrics['off_target_boundary_grazing_count'] for name, metrics in machines.items()}
    failures = []
    for row in silence.get('rows', []):
        if row.get('localized_negative_openers_checked'):
            localized_spill = row.get('localized_opener_bf16_act_max')
            if type(localized_spill) not in (int, float) or not 0 <= localized_spill < .02:
                failures.append(f"{row['id']}: held-out localized opener bf16 activation {localized_spill} must be < 0.02")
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
        trials = metrics.get('expected_retention_trials')
        if (not isinstance(trials, (list, tuple)) or not trials or len(set(trials)) != len(trials)
                or not isinstance(fractions, dict) or set(fractions) != set(trials)):
            failures.append('Machine1 retention needs a complete measured ambiguity-parent one/zero pair set')
        for trial, value in (fractions.items() if isinstance(fractions, dict) else ()):
            if type(value) not in (int, float) or not math.isfinite(value) or value < .25:
                failures.append(f'Machine1 {trial} retained fraction {value}; require >= 0.25 after native decay')
    if 'machine2' in machines:
        leak = machines['machine2'].get('off_target_read_act_max')
        if type(leak) not in (int, float) or not 0 <= leak < .02:
            failures.append('Machine2 off-target Read activation missing, nonfinite or outside [0, 0.02)')
        contrast = machines['machine2'].get('guard_contrast')
        for lane in ('key', 'query'):
            measured = contrast.get(lane, {}) if isinstance(contrast, dict) else {}
            if not isinstance(measured, dict):
                measured = {}
            on, off = measured.get('bf16_min_on_write_l2'), measured.get('bf16_max_off_write_l2')
            if not (all(type(measured.get(k)) is int and measured[k] > 0 for k in ('on', 'off'))
                    and all(type(v) in (int, float) and math.isfinite(v) for v in (on, off))
                    and on > off >= 0):
                failures.append(f'Machine2 held-out {lane} requires minimum positive bf16 write > maximum off-cursor write; got {on}, {off}')
        if 'rank_r' in machines['machine2']:
            binding = machines['machine2'].get('guard_binding') or {}
            for entry in ('cold', 'warm'):
                arm = binding.get('by_entry', {}).get(entry, {})
                pairs = arm.get('pairs')
                before, after = arm.get('mean_upstream'), arm.get('mean_candidate')
                if not (type(pairs) is int and pairs > 0
                        and all(type(v) in (int, float) and math.isfinite(v) for v in (before, after))
                        and after > before):
                    failures.append(f'S2 held-out {entry} NoPE matched-minus-decoy margin requires positive uplift on bound pairs; got {pairs} pairs, {before} to {after}')
    router, router_failures = _held_out_router_rail(plan or {}, obligations, core_cv or {})
    failures.extend(router_failures)
    return dict(status='failed' if failures else 'passed', failures=failures, held_out_router=router,
                aux_bg_max=max(aux, default=None), max_compiled_interior_act=interior,
                min_eyelid_cos=None, off_target_boundary_grazing_count=sum(grazing.values()) if machines else None,
                grazing_by_machine=grazing, expected_columns=expected,
                **{key: guard[key] for key in ('dtype', 'total_columns_checked', 'unhooked_forward_verified', 'recursive_hook_count_after')})


def render_payload_diagnostics(silence, shadow, path):
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    compiled = [row for row in silence['rows'] if row['status'] == 'compiled']
    left.bar(range(len(compiled)), [row['interior_act_max'] for row in compiled])
    left.axhline(.02, color='red'); left.set(title='Interior activation by compiled group', xlabel='Group (receipt order)')
    keys = ['cold_base', 'warm_base', 'warm_cartridge']
    right.bar(keys, [shadow[key] for key in keys]); right.axhline(0, color='black')
    right.set_title('At RETURN: logit( rows) − logit( empty)')
    fig.savefig(path); plt.close(fig)
