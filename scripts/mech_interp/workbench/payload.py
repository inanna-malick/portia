"""Measure and render payload and plan cursor silence."""
from __future__ import annotations

from .. import workbench as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch



@torch.no_grad()
def compute_payload_and_plan_cursor_silence(
    cartridge_dict: Dict[str, Any],
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: List[int],
    target_trajs: set[int],
) -> Dict[str, Any]:
    """
    Audit all `ModePlan:*` and `ModePayload:*` diodes on held-out `target_trajs` (`0` forward passes):
      - Evaluates `(pos_gate_min, interior_neg_gate_max, interior_act_max, interior_write_l2_max)`.
      - Detects both obligation-backed diodes (`Write Opener`, `CloseTag`) and `capture_row_banks`
        transition diodes (`ModePayload:Result` `pos=2`, `Abstain` `pos=0` ledges), flagging
        `"uncompiled_gap"` when `ModePayload:Result` or `ModePayload:Abstain[pos=0]` is absent!
    """
    banks = (cartridge_dict or {}).get("banks") or {}
    obligations = meta.get("obligations") or []
    if not obligations:
        return {"rows": [], "kv_parity_ceiling": 0.02, "max_compiled_interior_act": 0.0}

    target_layer = int(obligations[0]["layer"])
    X_all = tensors[f"activations.{target_layer}"].float()
    n_rows = int(X_all.shape[0])
    row_banks = meta.get("capture_row_banks") or []

    def _eval_pair(pos_idx: List[int], neg_idx: List[int], entries: List[Dict[str, Any]], dtype=torch.float32) -> Tuple[float, float, float, float]:
        if not entries:
            return 0.0, 0.0, 0.0, 0.0
        wg = _pkg.torch.cat([_pkg.torch.tensor(e["w_gate"], dtype=dtype) for e in entries], dim=0)
        wu = _pkg.torch.cat([_pkg.torch.tensor(e["w_up"], dtype=dtype) for e in entries], dim=0)
        wd = _pkg.torch.cat([_pkg.torch.tensor(e["w_down"], dtype=dtype) for e in entries], dim=1)
        if pos_idx:
            gp = X_all[pos_idx].to(dtype) @ wg.T
            pos_gmin = float(gp.max(dim=1).values.min().item())
        else:
            pos_gmin = 0.0
        if neg_idx:
            xn = X_all[neg_idx].to(dtype)
            gn = xn @ wg.T
            un = xn @ wu.T
            act_n = (_pkg.F.silu(gn) * un).abs()
            dh_n = (_pkg.F.silu(gn) * un) @ wd.T
            neg_gmax = float(gn.max().item())
            act_max = float(act_n.max().item())
            wl2_max = float(dh_n.float().norm(dim=-1).max().item())
        else:
            neg_gmax, act_max, wl2_max = 0.0, 0.0, 0.0
        return pos_gmin, neg_gmax, act_max, wl2_max

    runs: List[Tuple[str, int, int]] = []
    if len(row_banks) == n_rows and n_rows > 0:
        s_i = 0
        for i in range(1, n_rows + 1):
            if i == n_rows or row_banks[i] != row_banks[s_i] or traj_ids[i] != traj_ids[s_i]:
                runs.append((str(row_banks[s_i]), s_i, i))
                s_i = i

    r4_keys: set[bytes] = set()
    for ob in obligations:
        if ob.get("obligation_id") == "R4_result_readonly_answer":
            for r_i in ob.get("positive_prompt_indices", []):
                if 0 <= r_i < n_rows:
                    r4_keys.add(X_all[r_i].numpy().tobytes())

    audit_rows: List[Dict[str, Any]] = []
    claimed_slots_by_bank: Dict[str, set[Tuple[int, int]]] = {}

    non_orient_obs = [ob for ob in obligations if ob.get("bank_name") != "OrientTrunk"]
    obs_by_bank: Dict[str, List[Dict[str, Any]]] = {}
    for ob in non_orient_obs:
        obs_by_bank.setdefault(str(ob["bank_name"]), []).append(ob)

    def _group_wdown_runs(ents: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        grouped: List[List[Dict[str, Any]]] = []
        group_dirs: List[torch.Tensor] = []
        for e in ents:
            w_dir = _pkg.F.normalize(_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32).sum(dim=1), dim=0)
            if (not grouped or e.get('obligation_id') != grouped[-1][0].get('obligation_id')
                    or e.get('cursor_offset') != grouped[-1][0].get('cursor_offset')
                    or float(_pkg.torch.dot(w_dir, group_dirs[-1]).item()) < 0.9999):
                grouped.append([e])
                group_dirs.append(w_dir)
            else:
                grouped[-1].append(e)
        return grouped

    step0_cursor_rows_by_bank: Dict[str, set[int]] = {}
    for rb, lo_r, _ in runs:
        step0_cursor_rows_by_bank.setdefault(rb, set()).add(lo_r)
    for ob_w in obligations:
        oid_w = str(ob_w.get("obligation_id") or "")
        if oid_w.startswith("payload_write_opener_") or oid_w == "plan_probe_post_catalog":
            step0_cursor_rows_by_bank.setdefault(str(ob_w["bank_name"]), set()).update(
                int(r_w) for r_w in ob_w.get("positive_prompt_indices", [])
            )

    entries_by_bank = {}
    for bname, layer_map in banks.items():
        if not bname.startswith(('ModePayload:', 'ModePlan:')):
            continue
        entries_by_bank[bname] = sorted(
            ((layer_map or {}).get(str(target_layer)) or []),
            key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])),
        )
        for entry in entries_by_bank[bname]:
            offset = entry.get('cursor_offset')
            if offset is not None and type(offset) is not int:
                raise ValueError(f"{bname} {entry.get('obligation_id')} slot {entry['slot_lo']}: cursor_offset must be an integer, got {offset!r}")
    for bname, b_obs in sorted(obs_by_bank.items()):
        raw_ents = entries_by_bank.get(bname, [])
        if not raw_ents:
            continue
        for ob in b_obs:
            oid_str = str(ob['obligation_id'])
            grp_ents = [entry for entry in raw_ents if entry.get('obligation_id') == oid_str]
            if not grp_ents:
                continue
            for ent in grp_ents:
                key_s = (int(ent["slot_lo"]), int(ent["slot_hi"]))
                claimed_slots_by_bank.setdefault(bname, set()).add(key_s)
            p_rows = [r for r in ob.get("positive_prompt_indices", []) if not target_trajs or traj_ids[r] in target_trajs]
            n_rows_ob = [r for r in ob.get("negative_prompt_indices", []) if not target_trajs or traj_ids[r] in target_trajs]
            if oid_str.startswith("payload_write_opener_") or oid_str == "plan_probe_post_catalog":
                s0_exclude = step0_cursor_rows_by_bank.get(bname, set())
                n_int_only = [r for r in n_rows_ob if r not in s0_exclude]
                if n_int_only:
                    n_rows_ob = n_int_only
            by_offset = {}
            for ent in grp_ents:
                by_offset.setdefault(ent.get('cursor_offset'), []).append(ent)
            for offset, entries in by_offset.items():
                pg, ng, am, wm = _eval_pair(p_rows, n_rows_ob, entries)
                audit_rows.append({
                    "id": oid_str,
                    "bank": bname,
                    "cursor_offset": offset,
                    "positive_rows_checked": len(p_rows),
                    "status": "compiled",
                    "pos_gate_min": pg,
                    "interior_neg_gate_max": ng,
                    "interior_act_max": am,
                    "interior_write_l2_max": wm,
                })

    # Audit unclaimed step-0 / Result pos=2 bank entries via capture_row_banks runs
    from ..fisher_compiler.capture import localized_abstain_openers
    localized = localized_abstain_openers(meta)
    has_result_diode = False
    has_abstain_step0 = False
    for bname, raw_ents in sorted(entries_by_bank.items()):
        claimed = claimed_slots_by_bank.get(bname, set())
        unclaimed = [e for e in raw_ents if (int(e["slot_lo"]), int(e["slot_hi"])) not in claimed]
        unclaimed_groups = _group_wdown_runs(unclaimed)
        for u_idx, grp_ents in enumerate(unclaimed_groups):
            if bname == "ModePayload:Result":
                has_result_diode = True
                p_res: List[int] = []
                n_res: List[int] = []
                for run_k, (rb, lo_r, hi_r) in enumerate(runs):
                    if rb != "ModePayload:Result" or hi_r - lo_r < 4:
                        continue
                    if target_trajs and traj_ids[lo_r] not in target_trajs:
                        continue
                    orient_row: Optional[int] = None
                    if run_k >= 1 and runs[run_k - 1][0] == "OrientTrunk" and traj_ids[runs[run_k - 1][1]] == traj_ids[lo_r]:
                        orient_row = runs[run_k - 1][1]
                    elif (
                        run_k >= 2
                        and runs[run_k - 1][0] in ("ModePlan:Result", "Base")
                        and runs[run_k - 2][0] == "OrientTrunk"
                        and traj_ids[runs[run_k - 2][1]] == traj_ids[lo_r]
                    ):
                        orient_row = runs[run_k - 2][1]
                    is_r4 = (orient_row is not None and X_all[orient_row].numpy().tobytes() in r4_keys) or (not r4_keys)
                    if is_r4:
                        p_res.append(lo_r + 2)
                        n_res.extend([lo_r, lo_r + 1, *range(lo_r + 3, hi_r)])
                    else:
                        n_res.extend(range(lo_r, hi_r))
                pg, ng, am, wm = _eval_pair(p_res, n_res, grp_ents)
                audit_rows.append({
                    "id": f"ModePayload:Result[pos=2#{u_idx}]",
                    "bank": bname,
                    "status": "compiled",
                    "pos_gate_min": pg,
                    "interior_neg_gate_max": ng,
                    "interior_act_max": am,
                    "interior_write_l2_max": wm,
                })
            else:
                if bname == "ModePayload:Abstain" and grp_ents[0].get('cursor_offset') == 0:
                    has_abstain_step0 = True
                p_s0 = [
                    lo_r for rb, lo_r, hi_r in runs
                    if rb == bname and (not target_trajs or traj_ids[lo_r] in target_trajs)
                ]
                n_s0 = [
                    k for rb, lo_r, hi_r in runs
                    if rb == bname and (not target_trajs or traj_ids[lo_r] in target_trajs)
                    for k in range(lo_r + 1, hi_r)
                ]
                foreign = localized.get(grp_ents[0].get("obligation_id"), set())
                guard_foreign = [i for i in p_s0 if i in foreign]
                p_s0 = [i for i in p_s0 if i not in foreign]
                n_s0.extend(guard_foreign)
                target = grp_ents[0].get('starter_token_id')
                other_starters = []
                if target is not None:
                    gold = meta['capture_row_token_ids']
                    other_starters = [i for i in p_s0 if gold[i] != target]
                    n_s0.extend(other_starters)
                    p_s0 = [i for i in p_s0 if gold[i] == target]
                pg, ng, am, wm = _eval_pair(p_s0, n_s0, grp_ents)
                _, _, local_bf16_act, local_bf16_write = _eval_pair([], guard_foreign, grp_ents, torch.bfloat16)
                audit_rows.append({
                    "id": grp_ents[0].get('obligation_id', f"{bname}[pos=0#{u_idx}]"),
                    'cursor_offset': grp_ents[0].get('cursor_offset'),
                    'positive_rows_checked': len(p_s0),
                    'localized_negative_openers_checked': len(guard_foreign),
                    'other_english_openers_checked': len(other_starters),
                    'localized_opener_bf16_act_max': local_bf16_act,
                    'localized_opener_bf16_write_l2_max': local_bf16_write,
                    "bank": bname,
                    "status": "compiled",
                    "pos_gate_min": pg,
                    "interior_neg_gate_max": ng,
                    "interior_act_max": am,
                    "interior_write_l2_max": wm,
                })

    if not has_result_diode:
        audit_rows.append({
            "id": "ModePayload:Result[pos=2_MISSING]",
            "bank": "ModePayload:Result",
            "status": "uncompiled_gap",
            "pos_gate_min": 0.0,
            "interior_neg_gate_max": 0.0,
            "interior_act_max": 0.0,
            "interior_write_l2_max": 0.0,
        })
    if not has_abstain_step0:
        audit_rows.append({
            "id": "ModePayload:Abstain[pos=0_MISSING]",
            "bank": "ModePayload:Abstain",
            "status": "uncompiled_gap",
            "pos_gate_min": 0.0,
            "interior_neg_gate_max": 0.0,
            "interior_act_max": 0.0,
            "interior_write_l2_max": 0.0,
        })

    compiled_acts = [r["interior_act_max"] for r in audit_rows if r["status"] == "compiled"]
    return {
        "rows": audit_rows,
        "kv_parity_ceiling": 0.02,
        "max_compiled_interior_act": max(compiled_acts, default=0.0),
    }


@torch.no_grad()
def probe_result_and_abstain_cursor_shadowing(
    model: torch.nn.Module,
    tokenizer: Any,
    cartridge_dict: Optional[Dict[str, Any]],
    *,
    target_layer: Optional[int] = None,
    capture_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate held-out, worker-recorded Result selectors and English refusal openings."""
    from ..fisher_compiler.capture import _unwrap_sql_circuit_plan
    from ..sql_organs.diagnostics_and_rails import v5_shadow
    from ..sql_organs.operational_replay import load_operational_tapes
    from ..sql_organs.wire_templates import result_contract

    if not capture_meta or not capture_meta.get('operational_tape') or not capture_meta.get('lowered_circuit_plan'):
        return {'skipped': 'The capture has no operational tapes and frozen SQL plan for the shadow probe.'}
    plan = _unwrap_sql_circuit_plan(capture_meta['lowered_circuit_plan'])
    fork = result_contract(plan, tokenizer)
    abstain, = [s for s in plan['shared_induction_ledges'] if s['name'] == 'payload_abstain_refusal_step0']
    guard = [t for t in load_operational_tapes(capture_meta, tokenizer) if t.world_id % 2 == 1]
    report = v5_shadow(model, tokenizer, cartridge_dict or {'banks': {}}, fork, abstain, tapes=guard)
    source = report['sources']['Result/warm']
    tape, = [t for t in guard if t.fixture == source['trajectory'] and t.world_id == source['world']]
    stop = source['stop']
    ids = list(tape.ids[:stop])
    history = tape.spans[:tape.history_size]
    ancestors = [s for s in history if s.bank == 'ModePayload:Result']
    observations = [history[i] for i in tape.observations]
    ranges = {name: (spans[-1].start, spans[-1].stop)
              for name, spans in [('ancestor_result', ancestors), ('tool_observation', observations)] if spans}
    if ranges:
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        report['warm_gqa_source_competition'] = _pkg.probe_gqa_source_span_competition(
            model, tokenizer, text, fork['promote_token_id'], fork['suppress_token_ids'][0], {},
            target_layer=target_layer, input_ids_override=ids, source_token_ranges=ranges)
    return report


def render_payload_cursor_shadowing_and_silence_card(
    silence_data: Dict[str, Any],
    shadowing_data: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render `fig6_payload_cursor_shadowing_and_interior_silence.png`."""
    fig, axes = _pkg.plt.subplots(1, 2, figsize=(18.8, 8.2), dpi=160, constrained_layout=True)
    ax_l, ax_r = axes[0], axes[1]

    rows = silence_data.get("rows") or []
    if rows:
        y = _pkg.np.arange(len(rows))[::-1]
        lbls = [
            f"{r['id']} {'[GAP!]' if r['status'] == 'uncompiled_gap' else ''}".strip()
            for r in rows
        ]
        acts = [float(r.get("interior_act_max", 0.0)) for r in rows]
        colors = [
            "#b2182b" if r["status"] == "uncompiled_gap" else ("#d95f02" if a > 0.02 else "#1b9e77")
            for r, a in zip(rows, acts)
        ]
        ax_l.barh(y, acts, color=colors, alpha=0.88, edgecolor="#212529")
        ax_l.axvline(float(silence_data.get("kv_parity_ceiling", 0.02)), color="#b2182b", linestyle="--", linewidth=1.4, label="KV-Parity Ceiling (act = 0.02)")
        for yi, r in zip(y, rows):
            txt = (
                "UNCOMPILED IN CARTRIDGE"
                if r["status"] == "uncompiled_gap"
                else f"pos_gmin={r['pos_gate_min']:+.2f} | neg_gmax={r['interior_neg_gate_max']:+.2f}"
            )
            ax_l.text(max(r["interior_act_max"], 0.0) + 0.002, yi, txt, va="center", fontsize=7.2, family="monospace")
        ax_l.set_yticks(y)
        ax_l.set_yticklabels(lbls, fontsize=7.4, family="monospace")
        ax_l.set_xlim(0.0, max(max(acts, default=0.05) * 1.55, 0.06))
        ax_l.set_xlabel("Max Interior Non-Cursor Activation |SiLU(g) * u|")
        ax_l.legend(loc="lower right", fontsize=8.0)
        ax_l.grid(axis="x", alpha=0.25)
    elif silence_data.get("skipped_fast_cv"):
        ax_l.text(
            0.5,
            0.5,
            "Skipped under --fast-cv\n(ModePlan/ModePayload CV fold not compiled;\nrefusing to substitute in-sample full fit)",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    else:
        ax_l.text(0.5, 0.5, "No ModePlan / ModePayload diodes audited", ha="center", va="center")
    sil_prov_tag = str(silence_data.get("title_tag") or "").strip()
    sil_title_pfx = f"A. {sil_prov_tag} " if sil_prov_tag else "A. "
    ax_l.set_title(
        f"{sil_title_pfx}Span-Interior Silence & Missing-Diode Gap Audit\n"
        f"Max Compiled Interior |SiLU(g)*u| = {silence_data.get('max_compiled_interior_act', 0.0):.4f}",
        fontsize=9.4,
        fontweight="bold",
    )

    if not shadowing_data or shadowing_data.get('skipped'):
        ax_r.set_axis_off()
        ax_r.text(.5, .5, (shadowing_data or {}).get('skipped', 'No operational shadow measurements.'), ha='center', va='center', transform=ax_r.transAxes)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=160)
        _pkg.plt.close(fig)
        return out_png
    res_m = shadowing_data
    abs_m = res_m['abstain_pos0_margins']
    bar_items = [
        ("Result fork\nCold base", res_m['cold_base'], "#2b83ba"),
        ("Result fork\nWarm base", res_m['warm_base'], "#d7191c"),
        ("Result fork\nWarm cartridge", res_m['warm_cartridge'], "#1b9e77"),
        ("Abstain opener\nBase", abs_m['base'], "#7570b3"),
        ("Abstain opener\nCartridge", abs_m['cartridge'], "#66a61e"),
    ]
    dla = res_m.get('warm_gqa_source_competition', {}).get('span_dla_all_gqa', {})
    bar_items.extend((label, dla[name], color) for name, label, color in [
        ('ancestor_result', 'Base GQA DLA\nPrior Result', '#fc8d59'),
        ('tool_observation', 'Base GQA DLA\nLatest observation', '#91bfdb')] if name in dla)
    xb = _pkg.np.arange(len(bar_items))
    vals_b = [v for _, v, _ in bar_items]
    ax_r.bar(xb, vals_b, color=[c for _, _, c in bar_items], edgecolor="#212529", width=0.58)
    ax_r.axhline(0.0, color="#212529", linewidth=1.1)
    ylo = min(min(vals_b, default=0.0), 0.0)
    yhi = max(max(vals_b, default=0.0), 0.0)
    yspan = max(yhi - ylo, 0.5)
    ax_r.set_ylim(ylo - 0.24 * yspan, yhi + 0.24 * yspan)
    for xi, vi in zip(xb, vals_b):
        ypad = 0.04 * yspan if vi >= 0 else -0.04 * yspan
        ax_r.text(
            xi,
            vi + ypad,
            f"{vi:+.2f}",
            ha="center",
            va="bottom" if vi >= 0 else "top",
            fontsize=7.8,
            fontweight="bold",
        )
    ax_r.set_xticks(xb)
    ax_r.set_xticklabels([lbl for lbl, _, _ in bar_items], fontsize=7.8)
    ax_r.set_ylabel("Token margin or source contribution (logits)")
    ax_r.grid(axis="y", alpha=0.25)
    ax_r.set_title("Held-out worker prefixes at the recorded Result and Abstain cursors", fontsize=9.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    _pkg.plt.close(fig)
    return out_png
