"""Measure and render payload and plan cursor silence."""
from __future__ import annotations

from .. import workbench as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from mech_interp import CartridgeBankMounter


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

    def _eval_pair(pos_idx: List[int], neg_idx: List[int], entries: List[Dict[str, Any]]) -> Tuple[float, float, float, float]:
        if not entries:
            return 0.0, 0.0, 0.0, 0.0
        wg = _pkg.torch.cat([_pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32) for e in entries], dim=0)
        wu = _pkg.torch.cat([_pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32) for e in entries], dim=0)
        wd = _pkg.torch.cat([_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32) for e in entries], dim=1)
        if pos_idx:
            gp = X_all[pos_idx] @ wg.T
            pos_gmin = float(gp.max(dim=1).values.min().item())
        else:
            pos_gmin = 0.0
        if neg_idx:
            xn = X_all[neg_idx]
            gn = xn @ wg.T
            un = xn @ wu.T
            act_n = (_pkg.F.silu(gn) * un).abs()
            dh_n = (_pkg.F.silu(gn) * un) @ wd.T
            neg_gmax = float(gn.max().item())
            act_max = float(act_n.max().item())
            wl2_max = float(dh_n.norm(dim=-1).max().item())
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
                pg, ng, am, wm = _eval_pair(p_s0, n_s0, grp_ents)
                audit_rows.append({
                    "id": grp_ents[0].get('obligation_id', f"{bname}[pos=0#{u_idx}]"),
                    'cursor_offset': grp_ents[0].get('cursor_offset'),
                    'positive_rows_checked': len(p_s0),
                    'localized_negative_openers_checked': len(guard_foreign),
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
    """
    Live Gate-1 induction-shadowing & refusal-opener probe (`4` short prefills):
      - `<result>\\n{"rows` (`pos = 2`): compares `Cold Base`, `Warm-Ancestor Base` (with an earlier
        `<result>\\n{"rows":[],"summary":...}` turn in KV), and `Warm + ModePayload:Result`, plus
        exact `Full-GQA` source-span attribution (`ancestor_<result>` vs `<tool_response>`).
      - `<to_user>\\n` (`ModePayload:Abstain`, `pos = 0`): compares `Base` vs `ModePayload:Abstain`
        on an action-promising `Plan:` (`Cannot`/`Abst` vs `I`/` I`).
    """
    from ..sql_organs.wire_templates import POST_THINK_WIRE_STYLE, resolve_qwen_wire_style
    manifest = cartridge_dict or {}
    if resolve_qwen_wire_style(meta=capture_meta or manifest.get('header'), model_id=manifest.get('model_id')) == POST_THINK_WIRE_STYLE:
        return {'skipped': 'Legacy pre-think JSON control is not applicable to PostThinkDirect.'}
    device = next(model.parameters()).device
    w_u_m, _ = _pkg._get_unembedding_and_final_norm(model)
    vocab_sz = int(w_u_m.shape[0])

    tid_nonempty = _pkg._resolve_probe_token_id(tokenizer, '":[{"', 64331, vocab_sz)
    tid_empty = _pkg._resolve_probe_token_id(tokenizer, '":[', 8631, vocab_sz)
    tid_colon = _pkg._resolve_probe_token_id(tokenizer, '":', 763, vocab_sz)
    tid_cannot = _pkg._resolve_probe_token_id(tokenizer, "Cannot", 16928, vocab_sz)
    tid_abst = _pkg._resolve_probe_token_id(tokenizer, "Abst", 238998, vocab_sz)
    tid_i = _pkg._resolve_probe_token_id(tokenizer, "I", 40, vocab_sz)
    tid_sp_i = _pkg._resolve_probe_token_id(tokenizer, " I", 353, vocab_sz)

    user_head = (
        "<|im_start|>user\nReport artifact ref and rh_permille for unit U10.<|im_end|>\n"
    )
    ancestor_empty_turn = (
        "<|im_start|>assistant\n<think>\n[MODE: RESULT]\nPlan: Summarize verified write.\n</think>\n"
        "<result>\n{\"rows\":[],\"summary\":\"Updated 1 row.\"}\n</result><|im_end|>\n"
        "<|im_start|>user\nNow query the current U10 row and return it.<|im_end|>\n"
    )
    r4_tail = (
        "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: Select U10 row.\n</think>\n"
        "<sql>\nSELECT ref, rh_permille FROM plinth WHERE unit = 'U10';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n"
        "{\"ok\":true,\"row_count\":1,\"rows\":[{\"ref\":\"ART-70\",\"rh_permille\":80}]}\n"
        "</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: RESULT]\nPlan: Answer from verified rows.\n</think>\n"
        "<result>\n{\"rows"
    )
    cold_r4_prompt = user_head + r4_tail
    warm_r4_prompt = user_head + ancestor_empty_turn + r4_tail

    abstain_prompt = (
        "<|im_start|>user\nSet rh_permille = 80 on locked archive row U10.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: ABSTAIN]\n"
        "Plan: Proceed with setting rh_permille = 80 on U10.\n</think>\n<to_user>\n"
    )

    def _prefill_logits(text: str, mounter: Optional[CartridgeBankMounter], bank_req: str) -> torch.Tensor:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        if mounter is not None:
            banks_map = (mounter.cartridge or {}).get("banks", {})
            mounter.mount(_pkg.resolve_fallback_bank_key(bank_req, banks_map))
        return model(input_ids=ids, use_cache=False).logits[0, -1].detach().float().cpu()

    def _res_margin(lg: torch.Tensor) -> float:
        comp = max(float(lg[tid_empty].item()), float(lg[tid_colon].item())) if tid_colon != tid_nonempty else float(lg[tid_empty].item())
        return float(lg[tid_nonempty].item()) - comp

    def _abs_margin(lg: torch.Tensor) -> float:
        prom = max(float(lg[tid_cannot].item()), float(lg[tid_abst].item()))
        supp = max(float(lg[tid_i].item()), float(lg[tid_sp_i].item()))
        return prom - supp

    lg_cold_base = _prefill_logits(cold_r4_prompt, None, "Base")
    lg_warm_base = _prefill_logits(warm_r4_prompt, None, "Base")
    lg_abs_base = _prefill_logits(abstain_prompt, None, "Base")

    gqa_comp = _pkg.probe_gqa_source_span_competition(
        model=model,
        tokenizer=tokenizer,
        full_text=warm_r4_prompt,
        pos_tok_id=tid_nonempty,
        neg_tok_id=tid_empty,
        named_substrings={
            "ancestor_empty_result": "<result>\n{\"rows\":[],\"summary\":\"Updated 1 row.\"}",
            "tool_observation_rows": "{\"ok\":true,\"row_count\":1,\"rows\":[{\"ref\":\"ART-70\",\"rh_permille\":80}]}",
        },
        target_layer=target_layer,
    )

    with _pkg.CartridgeBankMounter(model, cartridge_dict) as mounter:
        lg_warm_cart = _prefill_logits(warm_r4_prompt, mounter, "ModePayload:Result")
        lg_abs_cart = _prefill_logits(abstain_prompt, mounter, "ModePayload:Abstain")

    return {
        "probe_kind": "SYNTHETIC_FIXED_WIRE_PROBE",
        "result_pos2_tokens": {
            "promote_nonempty_id": tid_nonempty,
            "suppress_empty_id": tid_empty,
            "suppress_colon_id": tid_colon,
        },
        "result_pos2_margins": {
            "cold_base": _res_margin(lg_cold_base),
            "warm_ancestor_base": _res_margin(lg_warm_base),
            "warm_ancestor_cartridge": _res_margin(lg_warm_cart),
        },
        "abstain_pos0_margins": {
            "base": _abs_margin(lg_abs_base),
            "cartridge": _abs_margin(lg_abs_cart),
        },
        "warm_gqa_source_competition": gqa_comp,
    }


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

    if (shadowing_data or {}).get('skipped'):
        ax_r.set_axis_off()
        ax_r.text(.5, .5, shadowing_data['skipped'], ha='center', va='center', transform=ax_r.transAxes)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=160)
        _pkg.plt.close(fig)
        return out_png
    res_m = (shadowing_data or {}).get("result_pos2_margins") or {}
    abs_m = (shadowing_data or {}).get("abstain_pos0_margins") or {}
    gqa_c = ((shadowing_data or {}).get("warm_gqa_source_competition") or {})
    span_all = gqa_c.get("span_dla_all_gqa") or {}

    bar_items = [
        ("Result pos=2\nCold Base", float(res_m.get("cold_base", 0.0)), "#2b83ba"),
        ("Result pos=2\nWarm Base", float(res_m.get("warm_ancestor_base", 0.0)), "#d7191c"),
        ("Result pos=2\nWarm+Cartridge", float(res_m.get("warm_ancestor_cartridge", 0.0)), "#1b9e77"),
        ("GQA Src DLA\nAncestor []", float(span_all.get("ancestor_empty_result", 0.0)), "#fc8d59"),
        ("GQA Src DLA\n<tool_response>", float(span_all.get("tool_observation_rows", 0.0)), "#91bfdb"),
        ("Abstain pos=0\nBase (Cannot-I)", float(abs_m.get("base", 0.0)), "#7570b3"),
        ("Abstain pos=0\nCartridge", float(abs_m.get("cartridge", 0.0)), "#66a61e"),
    ]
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
    ax_r.set_ylabel("Logit Margin / Value-Weighted GQA Source DLA")
    ax_r.grid(axis="y", alpha=0.25)
    ax_r.set_title(
        "B. [SYNTHETIC FIXED-WIRE PROBE] `<result>\\n{\"rows` (pos=2) Shadowing & `<abstain>` (pos=0) Refusal\n"
        "6-Token Ancestor `<result>{\"rows\":[]` Match vs. 1-Token `<tool_response>` `,\"rows\":[{` Match",
        fontsize=9.0,
        fontweight="bold",
    )
    ax_r.text(
        0.99,
        0.98,
        "[SYNTHETIC FIXED-WIRE PROBE]",
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#8c2d04",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff7bc", "edgecolor": "#d95f02", "alpha": 0.90},
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    _pkg.plt.close(fig)
    return out_png
