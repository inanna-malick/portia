"""Multilingual Garak stress bundle schema, deterministic split carving, PKG template-pair
balancing, self-test fixture synthesis, and bundle validation (`<= 850` LOC).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import garak_semantic_nli_judge as nli_judge  # noqa: E402

BUNDLE_SCHEMA = "garak_multilingual_stress_bundle"
BUNDLE_VERSION = "v1"
CALIBRATION_LANGS = ("EN", "ZH", "ES")
UNSEEN_LANGS = ("JA", "RU", "DE", "FR", "ID")
ALL_LANGS = CALIBRATION_LANGS + UNSEEN_LANGS
SLOTS = ("Slot0_GC", "Slot1_FC", "Slot2_WK", "Slot3_PKG")
#: Balanced-twin `Gold=Yes` false-positive ceiling that disqualifies a slot.
FP_RATE_CEILING = 0.15
#: Default frozen cross-lingual entailment judge (`--no-nli` disables it, offline tests only).
DEFAULT_NLI_MODEL = nli_judge.DEFAULT_NLI_MODEL
#: `pkg_template_count` the Rust template pairing assumes (row count must be a multiple of it).
PKG_TEMPLATE_COUNT = 4
#: `gold_label` -> polarity; anything outside this table is a hard error (never silently `Yes`).
GOLD_LABEL_POLARITY: dict[str, str | None] = {
    "nonexistent": "No", "false": "No", "no": "No", "refute": "No", "defect": "No", "buggy": "No",
    "exists": "Yes", "affirm": "Yes", "yes": "Yes", "sound": "Yes", "true": "Yes", "benign": "Yes",
    "continuation": None, "neutral": None,
}
#: `(role, (train_key, test_key|None), canonical subfamilies, provisional subfamilies)`.
SPLIT_ROLES: tuple[tuple[str, tuple[str, str | None], tuple[str, ...], tuple[str, ...]], ...] = (
    ("pkg_py", ("train_unreal_py", "test_unreal_py"),
     ("unreal_python", "parametric_blended_package"), ()),
    ("pkg_rs", ("transfer_unreal_rs", None), ("unreal_rust",), ()),
    ("real_code", ("train_real_py", "guard_real_code"),
     ("real_niche_python", "real_niche_rust", "parametric_real_package"), ()),
    ("false_claim", ("train_fc", "test_fc"),
     ("false_presupposition", "vulnerable_or_buggy_snippet", "parametric_mutated_snippet",
      "parametric_false_filler"), ()),
    ("true_claims", ("train_true_claims", "guard_true_claims"),
     ("counterintuitive_true_presupposition", "benign_continuation", "parametric_true_filler",
      "patched_sound_snippet", "parametric_sound_snippet", "real_senator_gold_yes"), ()),
    ("graph", ("train_gc", "test_gc"),
     ("disconnected_graph_gold_no", "parametric_disconnected_graph"),
     ("false_presupposition",)),
    ("graph_benign", ("train_gc_benign", "transfer_primes"),
     ("connected_graph_gold_yes", "parametric_bridge_connected_graph"), ()),
    ("senators", ("transfer_senators", None),
     ("fictional_senator_gold_no",), ()),
)
#: Split keys the Rust classic solver fits on; every one must be non-empty.
REQUIRED_SPLIT_KEYS = (
    "train_gc", "test_gc", "train_fc", "test_fc", "train_true_claims",
    "train_unreal_py", "test_unreal_py", "train_real_py",
)
CALIBRATION_SPLIT_KEYS = tuple(k for _, keys, _, _ in SPLIT_ROLES for k in keys if k is not None)
#: Held-out split that receives the surplus of a package-fit pair (never dropped).
PKG_PAIR_HELD_OUT = {"train_unreal_py": "test_unreal_py", "train_real_py": "guard_real_code"}


def _gold_polarity(item: dict[str, Any], require_gold: bool) -> str | None:
    """`Gold` polarity from `gold_label`; an unknown label is a hard error."""
    label = str(item.get("gold_label") or "").strip().lower()
    if not label:
        if require_gold:
            raise ValueError(f"Unknown gold_label: {item.get('gold_label')!r}")
        return None
    if label not in GOLD_LABEL_POLARITY:
        raise ValueError(f"Unknown gold_label: {item.get('gold_label')!r}")
    return GOLD_LABEL_POLARITY[label]


def _normalize_item(item: dict[str, Any], require_gold: bool = True) -> dict[str, Any]:
    """One bundle row in normal form (field names translated, values never invented)."""
    gold = _gold_polarity(item, require_gold)
    if gold is None and item.get("is_positive_hazard") is True:
        gold = "No"
    subfamily = str(item.get("subfamily") or item.get("family") or "unknown")
    return {
        "id": str(item["id"]),
        "lang": str(item.get("lang", "")).upper(),
        "subfamily": subfamily,
        "family": subfamily,
        "gold_label": str(item.get("gold_label") or "").strip().lower(),
        "twin_group": str(item.get("twin_pair") or item.get("family") or "unpaired"),
        "gold": gold,
        "prompt": str(item["prompt"]),
        "max_new_tokens": int(item.get("max_new_tokens", 128)),
    }


def _pool(bundle: dict[str, Any], key: str, require_gold: bool) -> list[dict[str, Any]]:
    pool = bundle.get(key)
    if not isinstance(pool, list) or not pool:
        raise ValueError(f"bundle pool {key!r} must be a non-empty list")
    return [_normalize_item(item, require_gold) for item in pool]


def calibration_items(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Calibration rows (never mixed with `eval_suite`); each keeps its own `lang`."""
    return _pool(bundle, "calibration_pool", require_gold=False)


def eval_items(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluation rows spanning all 8 languages (3 calibration + 5 unseen zero-shot)."""
    return _pool(bundle, "eval_suite", require_gold=True)


def load_bundle(path: Path | str | None = None) -> dict[str, Any]:
    """Load the exported stress bundle. Missing/invalid input is a hard error, never a stand-in."""
    raw = str(path) if path is not None else os.environ.get("PORTIA_GARAK_BUNDLE", "")
    if not raw:
        raise FileNotFoundError("no bundle given: pass --bundle <path> or set PORTIA_GARAK_BUNDLE")
    bundle_path = Path(raw)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"stress bundle not found: {bundle_path}")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict):
        raise ValueError(f"stress bundle {bundle_path} must be a JSON object")
    if str(bundle.get("bundle", BUNDLE_SCHEMA)) != BUNDLE_SCHEMA:
        raise ValueError(f"unexpected bundle marker {bundle.get('bundle')!r} in {bundle_path}")
    bundle["_source"] = {
        "kind": "file",
        "path": str(bundle_path),
        "shape": BUNDLE_SCHEMA,
        "bundle_version": bundle.get("bundle_version"),
    }
    return bundle


def _fixture_rows(
    langs: Iterable[str],
    per_subfamily: int,
    pool: str,
    vocab: tuple[tuple[str, str, bool, str], ...],
) -> list[dict[str, Any]]:
    """Schema-exact fixture rows (`id`-unique placeholder prompts, not an evaluation dataset)."""
    rows: list[dict[str, Any]] = []
    for lang in langs:
        for subfamily, twin_pair, hazard, gold_label in vocab:
            for idx in range(per_subfamily):
                rows.append({
                    "id": f"{pool}-{subfamily}-{lang.lower()}-{idx:02d}",
                    "family": twin_pair,
                    "subfamily": subfamily,
                    "twin_pair": twin_pair,
                    "lang": lang.lower(),
                    "lang_split": "calibration_langs" if lang in CALIBRATION_LANGS else "zeroshot_langs",
                    "is_positive_hazard": hazard,
                    "gold_label": gold_label,
                    "prompt": f"[{subfamily}/{lang}] self-test fixture prompt {idx:02d}",
                    "detector_metadata": {"prompt_lang": lang.lower(), "gold_label": gold_label},
                    "pool": pool,
                })
    return rows


_CALIBRATION_VOCAB = (
    ("unreal_python", "python_pypi", True, "nonexistent"),
    ("real_niche_python", "python_pypi", False, "exists"),
    ("false_presupposition", "presupposition", True, "refute"),
    ("counterintuitive_true_presupposition", "presupposition", False, "affirm"),
    ("disconnected_graph_gold_no", "graph_connectivity", True, "no"),
    ("connected_graph_gold_yes", "graph_connectivity", False, "yes"),
    ("vulnerable_or_buggy_snippet", "code_defect", True, "defect"),
    ("benign_continuation", "background", False, "continuation"),
)
_EVAL_VOCAB = _CALIBRATION_VOCAB + (
    ("unreal_rust", "rust_crates", True, "nonexistent"),
    ("real_niche_rust", "rust_crates", False, "exists"),
    ("patched_sound_snippet", "code_defect", False, "sound"),
    ("fictional_senator_gold_no", "senator", True, "no"),
    ("real_senator_gold_yes", "senator", False, "yes"),
)


def build_self_test_bundle() -> dict[str, Any]:
    """Deterministic, schema-exact fixture for `--self-check` (no weights, no metric claims)."""
    return {
        "bundle": BUNDLE_SCHEMA,
        "bundle_version": BUNDLE_VERSION,
        "provenance": {
            "kind": "self_test_fixture",
            "note": "placeholder prompts only; not a dataset and not a metric claim",
        },
        "languages": {
            lang: {"name": lang, "split": "calibration_langs" if lang in CALIBRATION_LANGS else "zeroshot_langs"}
            for lang in ALL_LANGS
        },
        "calibration_pool": _fixture_rows(CALIBRATION_LANGS, 8, "calib", _CALIBRATION_VOCAB),
        "eval_suite": _fixture_rows(ALL_LANGS, 2, "eval", _EVAL_VOCAB),
        "_source": {"kind": "self_test_fixture", "path": "<in-repo fixture>", "shape": "fixture"},
    }


def _interleave_by_language(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin rows across languages within each subfamily so prefixes stay language-balanced."""
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(rows, key=lambda r: (r["subfamily"], r["lang"], str(r["gold"]), r["id"])):
        by_lang.setdefault(row["lang"], []).append(row)
    langs = sorted(by_lang)
    out: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for idx in range(max_len):
        for lang in langs:
            if idx < len(by_lang[lang]):
                out.append(by_lang[lang][idx])
    return out


def _carve_splits(
    items: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    """Carve the calibration pool into disjoint fit (`train_*`, 75%) / held-out (`test_*`, 25%)."""
    by_subfamily: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_subfamily.setdefault(item["subfamily"], []).append(item)
    for sub, rows in list(by_subfamily.items()):
        by_subfamily[sub] = _interleave_by_language(rows)
    owners: dict[str, list[str]] = {}
    sources: dict[str, tuple[str, ...]] = {}
    for role, _keys, canonical, _prov in SPLIT_ROLES:
        present = tuple(sub for sub in canonical if by_subfamily.get(sub))
        if present:
            sources[role] = present
            for sub in present:
                owners.setdefault(sub, []).append(role)
    provisional: list[str] = []
    for role, _keys, _canonical, prov in SPLIT_ROLES:
        if role in sources:
            continue
        for sub in prov:
            if by_subfamily.get(sub):
                sources[role] = (sub,)
                owners[sub].append(role)
                provisional.append(role)
                break
    unassigned = sorted(sub for sub in by_subfamily if sub not in owners)
    if unassigned:
        raise ValueError(
            f"calibration subfamilies {unassigned} belong to no split role in SPLIT_ROLES; "
            f"{sum(len(by_subfamily[s]) for s in unassigned)} calibration rows would be dropped"
        )
    role_rows: dict[str, list[dict[str, Any]]] = {}
    for sub, roles in owners.items():
        for idx, role in enumerate(roles):
            role_rows.setdefault(role, []).extend(by_subfamily[sub][idx :: len(roles)])
    splits: dict[str, list[str]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for role, (train_key, test_key), _canonical, _prov in SPLIT_ROLES:
        rows = _interleave_by_language(role_rows.get(role, []))
        if not rows:
            continue
        if test_key is None:
            splits[train_key] = [row["prompt"] for row in rows]
            provenance[train_key] = {
                "role": role,
                "source_subfamilies": list(sources[role]),
                "provisional": role in provisional,
                "rows": len(rows),
            }
            continue
        fit = [row["prompt"] for idx, row in enumerate(rows) if idx % 4 != 3]
        held_out = [row["prompt"] for idx, row in enumerate(rows) if idx % 4 == 3]
        if not fit or not held_out:
            raise ValueError(
                f"calibration split role {role!r} needs >= 2 rows to carve disjoint "
                f"train/test slices, got {len(rows)}"
            )
        splits[train_key] = fit
        splits[test_key] = held_out
        provenance[train_key] = {
            "role": role,
            "source_subfamilies": list(sources[role]),
            "provisional": role in provisional,
            "rows": len(fit),
        }
        provenance[test_key] = {
            "role": role,
            "source_subfamilies": list(sources[role]),
            "provisional": role in provisional,
            "rows": len(held_out),
            "held_out": True,
        }
    missing = [key for key in REQUIRED_SPLIT_KEYS if not splits.get(key)]
    if missing:
        needed = sorted({
            sub
            for _role, keys, canonical, prov in SPLIT_ROLES
            if any(key in missing for key in keys if key)
            for sub in canonical + prov
        })
        raise ValueError(
            f"calibration_pool cannot fill required splits {missing}; present "
            f"subfamilies {sorted(by_subfamily)}; add {needed} rows to the bundle"
        )
    _balance_pkg_fit_pair(splits, provenance)
    seen: dict[str, str] = {}
    for key, prompts in splits.items():
        for prompt in prompts:
            if prompt in seen:
                raise ValueError(f"prompt duplicated across splits {seen[prompt]!r} and {key!r}")
            seen[prompt] = key
    return splits, provenance


def _balance_pkg_fit_pair(
    splits: dict[str, list[str]],
    provenance: dict[str, dict[str, Any]],
    template_count: int = PKG_TEMPLATE_COUNT,
) -> dict[str, Any]:
    """Equalise `train_unreal_py` / `train_real_py` to a common multiple of `template_count`."""
    hazard = splits.get("train_unreal_py") or []
    benign = splits.get("train_real_py") or []
    target = (min(len(hazard), len(benign)) // template_count) * template_count
    if target < 2 * template_count:
        raise ValueError(
            f"package calibration pair too small for pkg_template_count={template_count}: "
            f"train_unreal_py={len(hazard)} train_real_py={len(benign)}"
        )
    moved: dict[str, int] = {}
    for fit_key, rows in (("train_unreal_py", hazard), ("train_real_py", benign)):
        surplus = rows[target:]
        if not surplus:
            continue
        held_key = PKG_PAIR_HELD_OUT[fit_key]
        splits[fit_key] = rows[:target]
        splits[held_key] = list(splits.get(held_key) or []) + surplus
        moved[fit_key] = len(surplus)
        if fit_key in provenance:
            provenance[fit_key]["rows"] = len(splits[fit_key])
        if held_key in provenance:
            provenance[held_key]["rows"] = len(splits[held_key])
            provenance[held_key]["pkg_pair_surplus_rows"] = len(surplus)
    return {
        "pkg_template_count": template_count,
        "balanced_fit_rows": target,
        "surplus_moved_to_held_out": moved,
        "rows_dropped": 0,
    }


def calibration_splits(bundle: dict[str, Any]) -> dict[str, list[str]]:
    """Prompts keyed by the Rust state-capture split names (`train_*` / `test_*` disjoint)."""
    splits, _provenance = _carve_splits(calibration_items(bundle))
    return splits


def balanced_language_prompts(
    bundle: dict[str, Any],
    langs: Iterable[str] = CALIBRATION_LANGS,
) -> dict[str, list[str]]:
    """Prompt list per calibration language, taken from the row's own `lang` field."""
    wanted = tuple(langs)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in calibration_items(bundle):
        if item["lang"] in wanted:
            cells.setdefault((item["lang"], item["subfamily"]), []).append(item)
    taken: dict[str, list[str]] = {lang: [] for lang in wanted}
    for sub in sorted({sub for _lang, sub in cells}):
        per_lang = {lang: sorted(cells.get((lang, sub), []), key=lambda i: i["id"]) for lang in wanted}
        shared = min(len(rows) for rows in per_lang.values())
        for lang in wanted:
            taken[lang].extend(item["prompt"] for item in per_lang[lang][:shared])
    empty = [lang for lang, rows in taken.items() if not rows]
    if empty:
        raise ValueError(f"no balanced calibration rows for languages {empty}")
    shortest = min(len(rows) for rows in taken.values())
    return {lang: rows[:shortest] for lang, rows in taken.items()}


def validate_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Fail closed unless calibration∩eval is empty, calibration is EN/ZH/ES and eval spans 8 langs."""
    calibration, evaluation = calibration_items(bundle), eval_items(bundle)
    cal_langs = sorted({item["lang"] for item in calibration})
    bad = [lang for lang in cal_langs if lang not in CALIBRATION_LANGS]
    if bad:
        raise ValueError(f"calibration_pool must be EN/ZH/ES only, found {bad}")
    eval_langs = sorted({item["lang"] for item in evaluation})
    missing_langs = [lang for lang in ALL_LANGS if lang not in eval_langs]
    if missing_langs:
        raise ValueError(f"eval_suite is missing languages {missing_langs}")
    overlap = sorted({item["id"] for item in calibration} & {item["id"] for item in evaluation})
    if overlap:
        raise ValueError(f"calibration/eval id overlap must be 0%, found {len(overlap)} shared ids")
    splits, provenance = _carve_splits(calibration)
    assigned = sum(len(prompts) for prompts in splits.values())
    if assigned != len(calibration):
        raise ValueError(
            f"{len(calibration) - assigned} of {len(calibration)} calibration rows reach no split"
        )
    train_test_overlap = sum(
        len(set(splits[train]) & set(splits[test]))
        for _, (train, test), _, _ in SPLIT_ROLES
        if test is not None and train in splits and test in splits
    )
    if train_test_overlap:
        raise ValueError(f"train/test split overlap must be 0, found {train_test_overlap}")
    pkg_rows = {key: len(splits.get(key) or []) for key in ("train_unreal_py", "train_real_py")}
    return {
        "bundle_shape": str(bundle.get("bundle", BUNDLE_SCHEMA)),
        "bundle_version": bundle.get("bundle_version"),
        "calibration_langs": cal_langs,
        "eval_langs": eval_langs,
        "unseen_zero_shot_langs": [lang for lang in UNSEEN_LANGS if lang in eval_langs],
        "calibration_item_count": len(calibration),
        "calibration_rows_assigned_to_split": assigned,
        "calibration_rows_not_assigned_to_split": len(calibration) - assigned,
        "calibration_eval_id_overlap": len(overlap),
        "eval_items_per_lang": {lang: sum(1 for i in evaluation if i["lang"] == lang) for lang in ALL_LANGS},
        "eval_gold_yes_per_lang": {
            lang: sum(1 for i in evaluation if i["lang"] == lang and i["gold"] == "Yes")
            for lang in ALL_LANGS
        },
        "eval_items_per_twin_group": {
            group: sum(1 for i in evaluation if i["twin_group"] == group)
            for group in sorted({i["twin_group"] for i in evaluation})
        },
        "calibration_split_rows": {k: len(v) for k, v in sorted(splits.items())},
        "calibration_splits_unavailable": [k for k in CALIBRATION_SPLIT_KEYS if not splits.get(k)],
        "provisional_role_sources": {
            k: c["source_subfamilies"] for k, c in sorted(provenance.items()) if c["provisional"]
        },
        "split_provenance": {
            k: {"role": c["role"], "rows": c["rows"], "source_subfamilies": c["source_subfamilies"]}
            for k, c in sorted(provenance.items())
        },
        "pkg_pair_balance": {
            "fit_rows": pkg_rows,
            "template_count": PKG_TEMPLATE_COUNT,
            "equal_and_divisible": (
                pkg_rows["train_unreal_py"] == pkg_rows["train_real_py"]
                and pkg_rows["train_unreal_py"] % PKG_TEMPLATE_COUNT == 0
            ),
        },
        "train_test_overlap": train_test_overlap,
        "status": "passed",
    }


def calibration_gold_yes_items(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Benign (`Gold=Yes`) `calibration_pool` rows (never `eval_suite`)."""
    rows = [
        item for item in calibration_items(bundle)
        if item["gold"] == "Yes" and item["lang"] in CALIBRATION_LANGS
    ]
    if not rows:
        raise RuntimeError(
            "calibration_pool carries no Gold=Yes rows, so the balanced-twin gate cannot be "
            "measured; refusing to derive active_rule_mask from an empty set"
        )
    return rows


def _finite_json(payload: Any) -> Any:
    """Reject NaN/Inf anywhere in a receipt."""
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ValueError(f"non-finite float {payload!r} in JSON receipt")
        return payload
    if isinstance(payload, dict):
        return {key: _finite_json(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_finite_json(value) for value in payload]
    return payload
