"""Station S3: Deterministic leave-one-organ-out ablation and barnacle pruner.

Evaluates each named `OrganSliceSpec` inside a compiled multi-bank `WireCartridgeManifestJson` on
held-out `guard_trajs` using `compute_ribbon_crossfire_and_tail_margins`, classifying each organ as
`LOAD_BEARING`, `REDUNDANT_BARNACLE`, or `ACTIVELY_HARMFUL`, and emitting a compacted manifest with
non-contributing organs unbolted (`EarnedTrunkGate`).
"""
from __future__ import annotations

import copy
import math
from typing import Any, NamedTuple, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import CartridgeBankMounter, workbench as _workbench_pkg
from ..branch_tree_xray.lineage import MODE_ROUTE_TAGS, resolve_qwen35_header
from ..sql_organs.operational_replay import replay_tape
from ..workbench import ribbon as _ribbon_mod
from ..workbench.ribbon import compute_ribbon_crossfire_and_tail_margins
from .types import AblationVerdict, OrganAblationReport, OrganAblationRow, OrganSliceSpec

_ORIG_RIBBON_SCORER = compute_ribbon_crossfire_and_tail_margins
EntryKey = tuple[str, str, int]


_IndexedOrgan = NamedTuple("_IndexedOrgan", [("input_idx", int), ("spec", OrganSliceSpec), ("owned_keys", frozenset[EntryKey]), ("columns_removed", int), ("frobenius_norm_removed", float)])
_ManifestScore = NamedTuple("_ManifestScore", [("min_q05", float), ("worst_rule_id", str), ("worst_min", float), ("max_bleed", float), ("tails", dict[str, dict[str, float]])])
_EvalEnv = NamedTuple("_EvalEnv", [("meta", dict[str, Any]), ("tensors", dict[str, torch.Tensor]), ("traj_ids", list[int]), ("guard_trajs", set[int]), ("model", nn.Module | None), ("baseline_rule_keys", tuple[str, ...]), ("tgt_layer_key", str | None), ("rule_wd_unit", dict[str, list[list[float]]] | None)])


def _resolve_ribbon_scorer() -> Any:
    cands = (compute_ribbon_crossfire_and_tail_margins, _ribbon_mod.compute_ribbon_crossfire_and_tail_margins, _workbench_pkg.compute_ribbon_crossfire_and_tail_margins)
    return next((fn for fn in cands if fn is not _ORIG_RIBBON_SCORER), compute_ribbon_crossfire_and_tail_margins)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _entry_weight_f64(entry: dict[str, Any], key: str) -> torch.Tensor:
    if key not in entry or entry[key] is None:
        raise ValueError(f"Manifest slot entry missing {key!r}")
    raw = entry[key]
    t = raw.detach().to(dtype=torch.float64, device="cpu") if isinstance(raw, torch.Tensor) else torch.as_tensor(raw, dtype=torch.float64)
    if t.ndim != 2 or t.numel() == 0 or not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Manifest slot entry {key!r} must be a non-empty finite 2D matrix")
    return t


def _validate_and_index_slices(
    manifest_copy: dict[str, Any], organ_slices: Sequence[OrganSliceSpec]
) -> tuple[tuple[_IndexedOrgan, ...], int]:
    if not isinstance(manifest_copy, dict):
        raise ValueError("manifest must be a dict")
    raw_base_m = manifest_copy.get("base_intermediate_size")
    if not _is_strict_int(raw_base_m) or raw_base_m < 0:
        raise ValueError("manifest['base_intermediate_size'] must be a non-negative integer")
    banks = manifest_copy.get("banks")
    if not isinstance(banks, dict):
        raise ValueError("manifest['banks'] must be a dict")

    entry_bounds: dict[tuple[str, str], list[tuple[int, int, float]]] = {}
    baseline_columns = 0
    for bank_name, layer_map in banks.items():
        if not isinstance(bank_name, str) or not bank_name or not isinstance(layer_map, dict):
            raise ValueError(f"Invalid bank entry {bank_name!r} in manifest['banks']")
        for layer_key, entries in layer_map.items():
            if not isinstance(layer_key, str) or not layer_key or not isinstance(entries, list):
                raise ValueError(f"Invalid layer entry {bank_name!r}/{layer_key!r} in manifest['banks']")
            parsed_layer: list[tuple[int, int, float]] = []
            intervals: list[tuple[int, int]] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError(f"Slot entry in {bank_name!r}/{layer_key!r} must be a dict")
                e_lo, e_hi = entry.get("slot_lo"), entry.get("slot_hi")
                if not (_is_strict_int(e_lo) and _is_strict_int(e_hi) and 0 <= e_lo < e_hi):
                    raise ValueError(f"Invalid slot range [{e_lo!r}, {e_hi!r}) in {bank_name!r}/{layer_key!r}")
                sq_norm = sum(float(_entry_weight_f64(entry, k).pow(2).sum().item()) for k in ("w_gate", "w_up", "w_down"))
                parsed_layer.append((e_lo, e_hi, sq_norm))
                intervals.append((e_lo, e_hi))
                baseline_columns += e_hi - e_lo
            intervals.sort()
            if any(intervals[i - 1][1] > intervals[i][0] for i in range(1, len(intervals))):
                raise ValueError(f"Overlapping manifest slot entries in {bank_name!r}/{layer_key!r}")
            entry_bounds[(bank_name, layer_key)] = parsed_layer

    seen_names: set[str] = set()
    claimed_owner: dict[EntryKey, str] = {}
    indexed_organs: list[_IndexedOrgan] = []
    for input_idx, spec in enumerate(organ_slices):
        if not isinstance(spec, OrganSliceSpec) or not isinstance(spec.organ_name, str) or not spec.organ_name.strip():
            raise ValueError("OrganSliceSpec must have a non-empty string organ_name")
        if spec.organ_name in seen_names:
            raise ValueError(f"Duplicate organ_name in organ_slices: {spec.organ_name!r}")
        if not spec.spans:
            raise ValueError(f"OrganSliceSpec {spec.organ_name!r} must declare at least one span")
        seen_names.add(spec.organ_name)

        organ_keys: set[EntryKey] = set()
        cols_removed, frob_sq_sum = 0, 0.0
        for raw_span in spec.spans:
            if not isinstance(raw_span, tuple) or len(raw_span) != 4:
                raise ValueError(f"Invalid span {raw_span!r} in organ {spec.organ_name!r}")
            b_name, l_key, s_lo, s_hi = raw_span
            if not (isinstance(b_name, str) and isinstance(l_key, str) and _is_strict_int(s_lo) and _is_strict_int(s_hi) and 0 <= s_lo < s_hi):
                raise ValueError(f"Invalid span coordinates {raw_span!r} in organ {spec.organ_name!r}")
            if (b_name, l_key) not in entry_bounds:
                raise ValueError(f"Span {raw_span!r} in organ {spec.organ_name!r} references unknown bank/layer")

            layer_entries = entry_bounds[(b_name, l_key)]
            matched: list[int] = []
            for e_idx, (e_lo, e_hi, _sq) in enumerate(layer_entries):
                if (e_lo < s_hi and s_lo < e_hi) and not (e_lo >= s_lo and e_hi <= s_hi):
                    raise ValueError(f"Span {raw_span!r} in organ {spec.organ_name!r} straddles [{e_lo}, {e_hi})")
                if e_lo >= s_lo and e_hi <= s_hi:
                    matched.append(e_idx)
            if not matched:
                raise ValueError(f"Span {raw_span!r} in organ {spec.organ_name!r} matches 0 manifest entries")

            for e_idx in matched:
                key: EntryKey = (b_name, l_key, e_idx)
                if key in claimed_owner:
                    raise ValueError(f"Overlapping ownership on {key!r}: {claimed_owner[key]!r} vs {spec.organ_name!r}")
                claimed_owner[key] = spec.organ_name
                organ_keys.add(key)
                e_lo, e_hi, sq_norm = layer_entries[e_idx]
                cols_removed += e_hi - e_lo
                frob_sq_sum += sq_norm

        indexed_organs.append(_IndexedOrgan(input_idx, spec, frozenset(organ_keys), cols_removed, float(math.sqrt(frob_sq_sum))))
    return tuple(indexed_organs), baseline_columns


def _extract_orient_rule_witnesses(
    manifest_copy: dict[str, Any], meta: dict[str, Any]
) -> tuple[str | None, dict[int, str], dict[str, list[list[float]]]]:
    obligations = [ob for ob in (meta.get("obligations") or []) if ob.get("bank_name") == "OrientTrunk"]
    if not obligations:
        return None, {}, {}
    tgt_key = str(int(obligations[0]["layer"]))
    raw_entries = ((manifest_copy.get("banks") or {}).get("OrientTrunk") or {}).get(tgt_key) or []
    if not raw_entries:
        return tgt_key, {}, {}
    indexed = sorted(enumerate(raw_entries), key=lambda kv: (int(kv[1]["slot_lo"]), int(kv[1]["slot_hi"])))
    rule_ids = [str(ob["obligation_id"]) for ob in obligations]
    idx_to_rid: dict[int, str] = {}
    if any("obligation_id" in e for _, e in indexed):
        idx_to_rid = {i: str(e["obligation_id"]) for i, e in indexed if e.get("obligation_id") in rule_ids}
    else:
        runs: list[list[int]] = []
        run_wds: list[torch.Tensor] = []
        for orig_i, e in indexed:
            wu_dir = F.normalize(torch.as_tensor(e["w_down"], dtype=torch.float32).sum(dim=1), dim=0)
            if not runs or float(torch.dot(wu_dir, run_wds[-1]).item()) < 0.9999:
                runs.append([orig_i])
                run_wds.append(wu_dir)
            else:
                runs[-1].append(orig_i)
        if len(runs) >= len(rule_ids):
            idx_to_rid = {orig_i: rid for rid, r_idxs in zip(rule_ids, runs[: len(rule_ids)]) for orig_i in r_idxs}
        else:
            idx_to_rid = {orig_i: rule_ids[min(pos_i, len(rule_ids) - 1)] for pos_i, (orig_i, _) in enumerate(indexed)}

    rule_wd_unit: dict[str, list[list[float]]] = {}
    for rid in rule_ids:
        ents = [raw_entries[i] for i, r in idx_to_rid.items() if r == rid]
        if ents:
            wd = torch.cat([torch.as_tensor(e["w_down"], dtype=torch.float32) for e in ents], dim=1)
            rule_wd_unit[rid] = [[float(v)] for v in F.normalize(wd.sum(dim=1), dim=0).tolist()]
    return tgt_key, idx_to_rid, rule_wd_unit


def _scrub_replay_panel(tapes, worlds):
    """Retain a physical router cursor per fit world, rule, entry and latest observation class."""
    selected = {}
    for tape in sorted(tapes, key=lambda t: (t.cursor('router'), t.fixture)):
        if tape.world_id not in worlds or tape.decision['positive_router_row'] is None:
            continue
        latest = tape.observations[max(tape.observations)] if tape.observations else {}
        kind = latest.get('kind')
        cardinality = min(2, latest['visible_rows']) if kind == 'read' else None
        key = (tape.world_id, tape.decision['rule'], tape.decision['entry'], kind, cardinality)
        selected.setdefault(key, tape)
    if not any(key[3] == 'read' for key in selected):
        raise ValueError('S3 ToolObs decay scrub requires a recorded read before a fit-world router cursor')
    return tuple(selected.values())


def _native_router_tails(model, manifest, tapes, mode_ids):
    """Measure the unmasked mode margin after the candidate's complete bank-switched KV history."""
    values = {}
    with CartridgeBankMounter(model, manifest) as mounter:
        for tape in tapes:
            out = replay_tape(model, mounter, manifest, tape, stop=tape.cursor('router') + 1)
            logits = out.logits[0, -1]
            expected = tape.decision['expected_mode']
            other = [tid for mode, tid in mode_ids.items() if mode != expected]
            margin = (logits[mode_ids[expected]].float() - logits[other].float().max()).item()
            if not math.isfinite(margin):
                raise ValueError(f'{tape.fixture}: nonfinite native router margin during S3')
            values.setdefault(tape.decision['rule'], []).append(margin)
    return {rule: {'q05': torch.quantile(torch.tensor(margins), .05).item(), 'min': min(margins)}
            for rule, margins in values.items()}


def _score_manifest(cand_manifest: dict[str, Any], env: _EvalEnv, replay_panel=(), mode_ids=None) -> _ManifestScore:
    scorer = _resolve_ribbon_scorer()
    cf = scorer(cand_manifest, env.meta, env.tensors, list(env.traj_ids), set(env.guard_trajs), model=env.model)
    raw_tails = cf.get("rule_margin_tails") if isinstance(cf, dict) else None
    tails: dict[str, dict[str, float]] = dict(raw_tails) if isinstance(raw_tails, dict) else {}

    if (
        scorer is _ORIG_RIBBON_SCORER and env.model is None and env.baseline_rule_keys
        and env.tgt_layer_key is not None and env.rule_wd_unit and any(rk not in tails for rk in env.baseline_rule_keys)
    ):
        aug = copy.deepcopy(cand_manifest)
        orient = aug.setdefault("banks", {}).setdefault("OrientTrunk", {})
        tgt_list = list(orient.get(env.tgt_layer_key) or [])
        present_rids = {str(e.get("obligation_id")) for e in tgt_list if "obligation_id" in e}
        next_slot = max((int(e["slot_hi"]) for e in tgt_list), default=int(aug["base_intermediate_size"]))
        zero_row = [[0.0] * len(next(iter(env.rule_wd_unit.values())))]
        for rk in env.baseline_rule_keys:
            if rk not in present_rids and rk in env.rule_wd_unit:
                tgt_list.append({
                    "slot_lo": next_slot, "slot_hi": next_slot + 1, "obligation_id": rk,
                    "w_gate": zero_row, "w_up": zero_row, "w_down": env.rule_wd_unit[rk],
                })
                next_slot += 1
        orient[env.tgt_layer_key] = tgt_list
        cf_aug = scorer(aug, env.meta, env.tensors, list(env.traj_ids), set(env.guard_trajs), model=env.model)
        if isinstance(cf_aug, dict) and cf_aug.get("rule_margin_tails"):
            tails = dict(cf_aug["rule_margin_tails"])

    if replay_panel:
        tails = _native_router_tails(env.model, cand_manifest, replay_panel, mode_ids)
    if not tails:
        raise ValueError("compute_ribbon_crossfire_and_tail_margins returned empty rule_margin_tails")

    min_q05 = float(min(float(v["q05"]) for v in tails.values()))
    worst_rule_id, worst_min = min(((str(rid), float(v["min"])) for rid, v in tails.items()), key=lambda kv: kv[1])
    return _ManifestScore(min_q05, worst_rule_id, float(worst_min), float(cf["max_cross_mode_bleed_l2"]), tails)


def _filter_manifest(
    manifest_template: dict[str, Any],
    dropped_keys: set[EntryKey] | frozenset[EntryKey],
    *,
    compact: bool,
    stamp_orient_rids: tuple[str | None, dict[int, str]] = (None, {}),
) -> tuple[dict[str, Any], int]:
    out = copy.deepcopy(manifest_template)
    base_m = int(out["base_intermediate_size"])
    tgt_key, idx_to_rid = stamp_orient_rids
    banks_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    remaining_columns, max_used = 0, 0

    for bank_name, layer_map in out["banks"].items():
        new_layers: dict[str, list[dict[str, Any]]] = {}
        for layer_key, entries in layer_map.items():
            surviving: list[dict[str, Any]] = []
            for idx, e in enumerate(entries):
                if (bank_name, layer_key, idx) in dropped_keys:
                    continue
                if not compact and bank_name == "OrientTrunk" and layer_key == tgt_key and idx in idx_to_rid:
                    e.setdefault("obligation_id", idx_to_rid[idx])
                surviving.append(e)
            if not surviving:
                continue
            surviving.sort(key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])))
            if compact:
                cur = base_m
                for e in surviving:
                    width = int(e["slot_hi"]) - int(e["slot_lo"])
                    e["slot_lo"], e["slot_hi"] = cur, cur + width
                    cur += width
                max_used = max(max_used, cur - base_m)
                remaining_columns += cur - base_m
            else:
                remaining_columns += sum(int(e["slot_hi"]) - int(e["slot_lo"]) for e in surviving)
            new_layers[layer_key] = surviving
        if new_layers:
            banks_out[bank_name] = new_layers

    out["banks"] = banks_out
    if compact:
        out["widened_slots"] = 0 if max_used == 0 else max(2, ((max_used + 1) // 2) * 2)
    return out, remaining_columns


@torch.no_grad()
def evaluate_and_prune_organ_slices(
    manifest: dict[str, Any],
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    guard_trajs: set[int],
    organ_slices: Sequence[OrganSliceSpec],
    *,
    model: nn.Module | None = None,
    replay_tapes=(),
    tokenizer=None,
    margin_eps: float = 0.15,
    bleed_improvement_eps: float = 0.50,
) -> OrganAblationReport:
    """Run leave-one-organ-out evaluation over `organ_slices` and build a slot-compacted pruned manifest."""
    for name, val in (("margin_eps", margin_eps), ("bleed_improvement_eps", bleed_improvement_eps)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be a finite non-negative float, got {val!r}")

    manifest_work = copy.deepcopy(manifest)
    indexed_organs, baseline_columns = _validate_and_index_slices(manifest_work, organ_slices)

    base_env = _EvalEnv(meta, tensors, list(traj_ids), set(guard_trajs), model, (), None, None)
    replay_panel = ()
    mode_ids = None
    if any(spec.organ_name == "toolobs_decay_scrub" for spec in organ_slices):
        if model is None or tokenizer is None:
            raise ValueError("S3 ToolObs decay scrub requires the checkpoint and tokenizer for causal replay")
        replay_panel = _scrub_replay_panel(replay_tapes, base_env.guard_trajs)
        mode_ids = {mode: resolve_qwen35_header(tokenizer, mode)[0] for mode in MODE_ROUTE_TAGS}

    baseline_score = _score_manifest(manifest_work, base_env, replay_panel, mode_ids)
    tgt_key, idx_to_rid, rule_wd_unit = _extract_orient_rule_witnesses(manifest_work, meta)
    eval_env = _EvalEnv(meta, tensors, base_env.traj_ids, base_env.guard_trajs, model, tuple(baseline_score.tails.keys()), tgt_key, rule_wd_unit)
    stamp_spec = (tgt_key, idx_to_rid) if _resolve_ribbon_scorer() is _ORIG_RIBBON_SCORER else (None, {})

    m_eps, b_eps = float(margin_eps), float(bleed_improvement_eps)
    q05_floor, min_floor, bleed_ceil = baseline_score.min_q05 - m_eps, baseline_score.worst_min - m_eps, baseline_score.max_bleed + b_eps

    def _safe(sc: _ManifestScore) -> bool:
        if replay_panel and any(sc.tails[rule][metric] < values[metric] - m_eps
                                for rule, values in baseline_score.tails.items() for metric in ('q05', 'min')):
            return False
        return sc.min_q05 >= q05_floor and sc.worst_min >= min_floor and sc.max_bleed <= bleed_ceil

    rows: list[OrganAblationRow] = []
    harmful_cands: list[tuple[_IndexedOrgan, OrganAblationRow]] = []
    barnacle_cands: list[tuple[_IndexedOrgan, OrganAblationRow]] = []

    for item in indexed_organs:
        cand_manifest, _ = _filter_manifest(manifest_work, item.owned_keys, compact=False, stamp_orient_rids=stamp_spec)
        ablated_score = _score_manifest(cand_manifest, eval_env, replay_panel, mode_ids)
        delta_q05 = ablated_score.min_q05 - baseline_score.min_q05
        bleed_reduction = baseline_score.max_bleed - ablated_score.max_bleed
        if not _safe(ablated_score):
            verdict = AblationVerdict.LOAD_BEARING
        elif delta_q05 > m_eps or bleed_reduction > b_eps:
            verdict = AblationVerdict.ACTIVELY_HARMFUL
        else:
            verdict = AblationVerdict.REDUNDANT_BARNACLE

        row = OrganAblationRow(
            item.spec.organ_name, verdict, item.columns_removed, item.frobenius_norm_removed,
            baseline_score.min_q05, ablated_score.min_q05, float(delta_q05),
            baseline_score.worst_min, ablated_score.worst_min,
            baseline_score.max_bleed, ablated_score.max_bleed, ablated_score.worst_rule_id,
        )
        rows.append(row)
        if verdict == AblationVerdict.ACTIVELY_HARMFUL:
            harmful_cands.append((item, row))
        elif verdict == AblationVerdict.REDUNDANT_BARNACLE:
            barnacle_cands.append((item, row))

    harmful_cands.sort(key=lambda p: (
        -p[1].delta_min_q05_margin, -(baseline_score.max_bleed - p[1].ablated_max_bleed_l2),
        -p[1].columns_removed, -p[1].frobenius_norm_removed, p[0].input_idx,
    ))
    barnacle_cands.sort(key=lambda p: (
        -p[1].columns_removed, -p[1].frobenius_norm_removed, -p[1].delta_min_q05_margin, p[0].input_idx,
    ))

    accepted_dropped: set[EntryKey] = set()
    pruned_score = baseline_score
    for item, _row in harmful_cands + barnacle_cands:
        trial_dropped = accepted_dropped | item.owned_keys
        trial_manifest, _ = _filter_manifest(manifest_work, trial_dropped, compact=False, stamp_orient_rids=stamp_spec)
        trial_score = _score_manifest(trial_manifest, eval_env, replay_panel, mode_ids)
        if _safe(trial_score):
            accepted_dropped, pruned_score = trial_dropped, trial_score

    pruned_manifest, pruned_columns = _filter_manifest(manifest_work, accepted_dropped, compact=True)
    return OrganAblationReport(
        baseline_columns, pruned_columns,
        baseline_score.min_q05, pruned_score.min_q05,
        baseline_score.max_bleed, pruned_score.max_bleed,
        tuple(rows), pruned_manifest, tuple(t.fixture for t in replay_panel),
    )
