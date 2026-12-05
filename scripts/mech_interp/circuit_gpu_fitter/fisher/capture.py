"""Validate circuit plans, hydrate sidecars and bind capture provenance."""
from __future__ import annotations

from .. import fisher as _pkg

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from portia_schemas import resolved_sidecar_sha256
from portia_schemas._json import Field, parse_json, read_json_object
from portia_schemas.capture_and_plan import (
    capture_requires_router_binding, capture_sidecar_path, exact_router_token_modes,
    is_operational_capture, localized_abstain_openers, observed_disagreement, open_capture_router_modes,
    router_token_modes, row_trajectory_ids, sql_recipe, verify_calibration_worlds,
)

import torch
import torch.nn as nn
from ...activation_sidecar import read_activation_sidecar, tensors_content_sha256 as _compute_tensors_content_sha256
from .prosthetics import _resolve_final_norm_scale, _resolve_rmsnorm_convention_and_eps, _scale_raw_norm_weight

EPISODE_START_RULES = frozenset({
    "R0_chitchat_ask",
    "R1_probe_catalog_initial",
    "R7c_abstain_readonly_session",
})


def _unwrap_sql_circuit_plan(plan: dict, *, opened_sidecar: Path | None = None,
                             base_dir: Path = Path(".")) -> dict:
    recipe = sql_recipe(plan)
    digest = resolved_sidecar_sha256(plan, opened_sidecar=opened_sidecar, base_dir=base_dir)
    return recipe if digest is None else dict(recipe, activations_safetensors_sha256=digest)


def _try_peek_sql_circuit_plan(plan: object) -> dict:
    return {} if plan is None else sql_recipe(plan)


def verify_sql_plan_selection(selected, recorded, opened_sha, *, opened_sidecar, base_dir):
    if recorded is not None and selected["topology"] != recorded["topology"]:
        raise ValueError("selected SQL plan checkpoint topology differs from the captured plan")
    witnesses = {"lowered_circuit_plan": selected, "sidecar_bindings": (recorded or {}).get("sidecar_bindings", [])}
    expected = resolved_sidecar_sha256(witnesses, opened_sidecar=opened_sidecar, base_dir=base_dir)
    if opened_sha is not None and expected is not None and expected != opened_sha:
        raise ValueError("selected SQL plan sidecar SHA-256 differs from the opened capture")


def resolve_lowered_circuit_plan(
    capture_json_path: Path,
    meta: Dict[str, Any],
    circuit_plan_path: Optional[str | Path] = None,
    *,
    prefer_fresh_rust_plan: bool = False,
) -> dict:
    """Honor an explicit or recorded SQL plan. Obtain a requested fresh plan from Rust."""
    recorded = meta.get("lowered_circuit_plan")
    if recorded is not None:
        sql_recipe(recorded)
    if circuit_plan_path is not None:
        plan = read_json_object(circuit_plan_path)
        sql_recipe(plan)
        verify_sql_plan_selection(plan, recorded, meta.get("_opened_sidecar_bytes_sha256"),
                                  opened_sidecar=capture_sidecar_path(capture_json_path, meta),
                                  base_dir=capture_json_path.parent)
        return plan
    if recorded is not None and not prefer_fresh_rust_plan:
        return recorded
    cli_bin = _pkg.try_resolve_portia_cli_binary()
    if cli_bin is None:
        if prefer_fresh_rust_plan:
            raise RuntimeError(f"{capture_json_path}: fresh SQL recipe requires a portia-cli emitter")
        raise RuntimeError(f"{capture_json_path}: missing lowered plan; supply circuit_plan_path or portia-cli")
    with _pkg.tempfile.TemporaryDirectory() as tmp:
        plan_out = Path(tmp) / "plan.json"
        tokenizer = capture_json_path.parent / "tokenizer.json"
        flags = ["--tokenizer", str(tokenizer)] if tokenizer.is_file() else []
        if prefer_fresh_rust_plan and recorded is not None:
            flags.append("--refresh-sql-recipe")
        _pkg.subprocess.run([str(cli_bin), "compile", "--emit-circuit-plan", "--input-json",
                             str(capture_json_path), "--out-json", str(plan_out), *flags], check=True,
                            stdout=_pkg.subprocess.DEVNULL)
        emitted = read_json_object(plan_out)
    sql_recipe(emitted)
    verify_sql_plan_selection(emitted, recorded, meta.get("_opened_sidecar_bytes_sha256"),
                              opened_sidecar=capture_sidecar_path(capture_json_path, meta),
                              base_dir=capture_json_path.parent)
    return emitted


_PAIR_ID_KEYS = ("sibling_pairs.pair_trajectory_ids", "sibling_pairs.world_ids")


def _verified_router_token_modes(meta, root, tokenizer=None):
    opened = meta.get('_opened_router_vocabulary')
    if isinstance(opened, tuple):
        expected = dict(opened)
    elif tokenizer is not None and not capture_requires_router_binding(meta):
        expected = exact_router_token_modes(tokenizer)
    else:
        raise ValueError('Router fit policy requires a verified effective tokenizer')
    return router_token_modes(root, expected)


def require_compilable_capture(meta):
    verify_calibration_worlds(meta)
    scope = meta.get("capture_scope") or {}
    if meta.get("status") == "diagnostic_activations" or scope.get("reasons"):
        reasons = "; ".join(scope.get("reasons") or ["partial calibration coverage"])
        raise ValueError(f"diagnostic_activations cannot compile a production cartridge: {reasons}")
    if is_operational_capture(meta):
        native = meta.get('operational_tape') or {}
        if type(native.get('schema_version')) is not int or native['schema_version'] != 2:
            raise ValueError('publishing an operational cartridge requires v2 physical history, prompt and token ownership')
        _verified_router_token_modes(meta, Field(meta))


@dataclass(frozen=True)
class OracleFitPolicy:
    """Opt-in admission of supervised OrientTrunk decisions in the fit worlds."""
    exclude_warranted_disagreements: bool = False
    min_fit_worlds_per_rule: int = 0
    min_fit_trajectories_per_rule: int = 0

    def __post_init__(self):
        for name in ("min_fit_worlds_per_rule", "min_fit_trajectories_per_rule"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.exclude_warranted_disagreements) is not bool:
            raise ValueError("exclude_warranted_disagreements must be a boolean")

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--exclude-warranted-disagreements", action="store_true",
                            help="Withhold fit router labels contradicted by the observed unmasked mode and their isobar pairs.")
        parser.add_argument("--min-fit-worlds-per-rule", type=int, default=0,
                            help="Require each router rule to have positives in this many distinct fit worlds.")
        parser.add_argument("--min-fit-trajectories-per-rule", type=int, default=0,
                            help="Require this many distinct retained fit trajectories per router rule.")

    @classmethod
    def from_args(cls, args):
        return cls(getattr(args, "exclude_warranted_disagreements", False),
                   getattr(args, "min_fit_worlds_per_rule", 0),
                   getattr(args, "min_fit_trajectories_per_rule", 0))

    def select(self, meta, tensors, world_ids, fit_worlds, *, tokenizer=None):
        if self == OracleFitPolicy():
            return meta, set(), None
        if not world_ids or row_trajectory_ids(meta) != world_ids:
            raise ValueError("Oracle fit policy requires explicit row_trajectory_ids aligned to capture rows")
        root = Field(meta)
        banks = meta.get("capture_row_banks")
        if banks is not None and len(banks) != len(world_ids):
            raise ValueError("capture_row_banks must align with oracle decision rows")
        positives = {
            ob["obligation_id"]: set(ob["positive_prompt_indices"])
            for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"
        }
        if not positives:
            raise ValueError("Oracle fit policy requires OrientTrunk obligations")
        token_modes = _verified_router_token_modes(meta, root, tokenizer)
        expected_modes = {ob["obligation_id"]: ob.get("expected_mode")
                          for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"}
        supports = {rule: (set(), set(), set()) for rule in positives}
        accounted = {rule: set() for rule in positives}
        raw_worlds, trajectory_worlds = {}, {}
        unwarranted = set()
        withheld = set()
        for decision in root.get("oracle_decisions").items():
            row = decision.get("router_row").uint(len(world_ids) - 1)
            world = decision.get("world_id").uint(2**32 - 1)
            if world != world_ids[row] or row in raw_worlds:
                decision.fail("conflicting or duplicate router row/world")
            if banks is not None and banks[row] != "OrientTrunk":
                decision.fail("router row belongs to a different bank")
            raw_worlds[row] = world
            trajectory = decision.get("trajectory_id").text()
            if len(trajectory) != 64 or not _is_valid_sha256_hex(trajectory):
                decision.fail("invalid trajectory_id digest")
            if trajectory_worlds.setdefault(trajectory.lower(), world) != world:
                decision.fail("trajectory_id spans multiple worlds")
            rule = decision.get("rule").text()
            warranted = decision.get("warranted").boolean()
            if not warranted:
                unwarranted.add(row)
            disagrees = observed_disagreement(decision, token_modes, expected_modes.get(rule))
            in_fit = fit_worlds is None or world in fit_worlds
            exclude = in_fit and self.exclude_warranted_disagreements and warranted and disagrees
            if exclude:
                withheld.add(row)
            canonical = decision.get("positive_router_row")
            if canonical.value is None:
                continue
            positive = canonical.uint(len(world_ids) - 1)
            if not warranted or world_ids[positive] != world or positive not in positives.get(rule, ()):
                canonical.fail("positive_router_row conflicts with the warranted rule or world")
            if banks is not None and banks[positive] != "OrientTrunk":
                canonical.fail("supervised router row belongs to a different bank")
            accounted[rule].add(positive)
            if in_fit and not exclude:
                rows, worlds, trajectories = supports[rule]
                rows.add(positive)
                worlds.add(world)
                trajectories.add(trajectory.lower())

        report = {}
        obligations = []
        for ob in meta["obligations"]:
            rule = ob["obligation_id"]
            if ob["bank_name"] == "OrientTrunk":
                if accounted[rule] != positives[rule]:
                    raise ValueError(f"{rule}: oracle_decisions do not account for every supervised router row")
                rows, worlds, trajectories = supports[rule]
                report[rule] = dict(fit_positive_rows=len(rows), fit_worlds=len(worlds),
                                    fit_trajectories=len(trajectories))
                if len(worlds) < self.min_fit_worlds_per_rule or len(trajectories) < self.min_fit_trajectories_per_rule:
                    raise ValueError(f"{rule}: insufficient fit support ({len(worlds)} worlds, {len(trajectories)} trajectories)")
                if self.exclude_warranted_disagreements:
                    kept = [i for i in ob["positive_prompt_indices"]
                            if i in rows or (fit_worlds is not None and world_ids[i] not in fit_worlds)]
                    ob = dict(ob, positive_prompt_indices=kept)
            obligations.append(ob)

        excluded_pairs = set()
        if self.exclude_warranted_disagreements and any(k.startswith("sibling_pairs.post_") for k in tensors):
            pair_worlds = _pair_world_ids(meta, tensors)
            endpoint_fields = list(root.get("sibling_pairs").get("router_rows").items())
            if pair_worlds is None or len(endpoint_fields) != len(pair_worlds):
                raise ValueError("Sibling-pair router rows require aligned world IDs")
            for i, endpoints in enumerate(endpoint_fields):
                pair = [field.uint(len(world_ids) - 1) for field in endpoints.items()]
                if len(set(pair)) != 2 or len(pair) != 2 or any(
                        row in unwarranted or row not in raw_worlds or raw_worlds[row] != pair_worlds[i] for row in pair):
                    endpoints.fail("pair endpoints must be distinct warranted decisions from its world")
                if withheld.intersection(pair):
                    excluded_pairs.add(i)
        selected = dict(meta, obligations=obligations)
        if withheld:
            # Other trajectories can still supervise the same canonical cursor.
            selected["oracle_decisions"] = [
                dict(decision, positive_router_row=None) if decision["router_row"] in withheld else decision
                for decision in meta["oracle_decisions"]
            ]
        return selected, excluded_pairs, dict(
            exclude_warranted_disagreements=self.exclude_warranted_disagreements,
            min_fit_worlds_per_rule=self.min_fit_worlds_per_rule,
            min_fit_trajectories_per_rule=self.min_fit_trajectories_per_rule,
            withheld_fit_decisions=len(withheld), withheld_fit_pairs=len(excluded_pairs), rules=report)


def segment_capture_trajectories(meta: Dict[str, Any], n_rows: int) -> List[int]:
    if ids := row_trajectory_ids(meta):
        if len(ids) != n_rows:
            raise ValueError("Capture rows do not align with their world IDs")
        return ids
    starts: List[int] = []
    for ob in meta.get("obligations", []):
        if ob.get("obligation_id") in _pkg.EPISODE_START_RULES:
            starts.extend(int(i) for i in ob.get("positive_prompt_indices", []))
    starts = sorted(set(starts))
    if not starts:
        return [0] * n_rows
    traj_ids = [0] * n_rows
    cur_t = 0
    s_ptr = 0
    for r in range(n_rows):
        while s_ptr + 1 < len(starts) and r >= starts[s_ptr + 1]:
            s_ptr += 1
            cur_t = s_ptr
        traj_ids[r] = cur_t
    return traj_ids


def segment_capture_episodes(
    meta: Dict[str, Any],
    n_rows: int,
    world_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """Group bank rows by physical trajectory, keeping cross-validation on the independent world ID."""
    w_ids = list(world_ids) if world_ids is not None else _pkg.segment_capture_trajectories(meta, n_rows)
    if len(w_ids) != n_rows:
        raise ValueError("Capture rows do not align with their world IDs")
    if any(key in meta for key in ("oracle_decisions", "calibration_worlds", "observation_fork_arms")):
        return _recorded_episode_ids(meta, w_ids)

    # Historical bundles predate trajectory receipts. Keep their world/R0/R1 boundaries.
    ep_start_rules = {"R0_chitchat_ask", "R1_probe_catalog_initial"}
    starts_set: set[int] = {0}
    for r in range(1, n_rows):
        if w_ids[r] != w_ids[r - 1]:
            starts_set.add(r)

    ob_by_id = {ob.get("obligation_id"): ob for ob in meta.get("obligations", [])}
    for rid in ep_start_rules:
        ob = ob_by_id.get(rid)
        if ob:
            # The harvester appends the router decision first, then its prefill background.
            starts_set.update(int(idx) for idx in ob.get("positive_prompt_indices", []))

    starts = sorted(s for s in starts_set if 0 <= s < n_rows)
    ep_ids = [0] * n_rows
    cur_e = 0
    s_ptr = 0
    for r in range(n_rows):
        while s_ptr + 1 < len(starts) and r >= starts[s_ptr + 1]:
            s_ptr += 1
            cur_e = s_ptr
        ep_ids[r] = cur_e
    return ep_ids


def _recorded_episode_ids(meta, world_ids):
    n_rows = len(world_ids)
    if row_trajectory_ids(meta) != world_ids:
        raise ValueError("Recorded oracle decisions require explicit, aligned row_trajectory_ids")
    records = list(Field(meta).get("oracle_decisions").items())
    starts = [record.get("router_row").uint(n_rows - 1) for record in records]
    if n_rows and (not starts or starts[0] != 0):
        raise ValueError("oracle_decisions must cover every capture row starting at row zero")
    # The first trajectory-aware captures recorded each turn's first row but omitted its length.
    explicit_counts = any("capture_row_count" in record.obj() for record in records)
    banks = meta.get("capture_row_banks")
    if banks is not None and len(banks) != n_rows:
        raise ValueError("capture_row_banks must align with oracle decision rows")
    positives = {
        ob["obligation_id"]: set(ob["positive_prompt_indices"])
        for ob in meta.get("obligations", []) if ob["bank_name"] == "OrientTrunk"
    }
    accounted = {rule: set() for rule in positives}
    starts_set = set(starts)
    episodes = []
    trajectories = {}
    origins = {}
    for record, start, stop in zip(records, starts, [*starts[1:], n_rows]):
        count = stop - start
        if count <= 0 or (explicit_counts and record.get("capture_row_count").uint(n_rows) != count):
            record.fail("oracle decision ranges must be ordered and cover every capture row exactly once")
        world = record.get("world_id").uint(2**32 - 1)
        if any(row_world != world for row_world in world_ids[start:stop]):
            record.fail("oracle decision row range crosses world IDs")
        if banks is not None and banks[start] != "OrientTrunk":
            record.fail("router row belongs to a different bank")
        digest = record.get("trajectory_id").text()
        if len(digest) != 64 or not _is_valid_sha256_hex(digest):
            record.fail("invalid trajectory_id digest")
        digest = digest.lower()
        origin = (world, record.get("episode_index").uint(), record.get("tree_id").text(),
                  record.get("node_id").uint(), record.get("entry").one_of(("cold", "warm")),
                  record.get("variant").text())
        ep_id, previous = trajectories.setdefault(digest, (len(trajectories), origin))
        if previous != origin or origins.setdefault(origin, digest) != digest:
            record.fail("trajectory_id conflicts with its physical trajectory coordinates")
        episodes.extend([ep_id] * count)

        canonical = record.get("positive_router_row")
        if canonical.value is not None:
            index = canonical.uint(n_rows - 1)
            rule = record.get("rule").text()
            if (index not in starts_set or world_ids[index] != world or not record.get("warranted").boolean()
                    or index not in positives.get(rule, ())):
                canonical.fail("supervised cursor must name a warranted router row from its rule and world")
            accounted[rule].add(index)
    if accounted != positives:
        raise ValueError("oracle_decisions do not account for every supervised router row")
    return episodes


def cold_capture_episodes(meta, world_ids, episode_ids):
    if "oracle_decisions" in meta:
        return {episode_ids[d["router_row"]] for d in meta["oracle_decisions"] if d["entry"] == "cold"}
    first_by_world = {}
    for world, episode in zip(world_ids, episode_ids):
        first_by_world.setdefault(world, episode)
    return set(first_by_world.values())


def _pair_world_ids(meta, tensors, header_metadata=None):
    """All declarations describe the same ordered array of nullable u32 trajectory IDs."""
    ids = None
    nested = meta.get("sibling_pairs", {})
    for name in _PAIR_ID_KEYS:
        key = name.removeprefix("sibling_pairs.")
        declarations = [container[key] for container in (meta, nested) if isinstance(container, dict) and key in container]
        if name in tensors:
            declarations.append(tensors[name].tolist())
        for alias in (key, name):
            if header_metadata is not None and alias in header_metadata:
                declarations.append(parse_json(Field(header_metadata[alias], alias).text(), alias))
        for declared in declarations:
            values = [None if item.value is None else item.uint(2**32 - 1) for item in Field(declared, name).items()]
            if ids is not None and ids != values:
                raise ValueError(f"Conflicting sibling-pair world IDs: {name}")
            ids = values
    return ids


def _fit_sibling_pair_indices(tensors, meta, n_pairs, fit_trajs, diagnostics, excluded_pairs=()):
    """Resolve per-pair provenance before indexing midpoints *or* their centering weights."""
    keep = slice(None)
    status, used = "full_corpus", n_pairs
    ids = _pair_world_ids(meta or {}, tensors)
    if ids is not None and len(ids) != n_pairs:
        raise ValueError("Sibling-pair world IDs must align with the pair rows")
    if fit_trajs is not None:
        keep = [idx for idx, world in enumerate(ids or ()) if world is not None and world in fit_trajs]
        status = "omitted_unpartitioned" if ids is None else "fit_only"
        used = len(keep)
    if excluded_pairs:
        candidates = range(n_pairs) if fit_trajs is None else keep
        keep = [index for index in candidates if index not in excluded_pairs]
        used = len(keep)
    if diagnostics is not None:
        diagnostics.update(status=status, total_pairs=n_pairs, used_pairs=used)
    return keep, used


def _is_valid_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str) or len(val.strip()) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val.strip())


def load_capture_bundle(capture_json_path: str | Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load capture metadata + `.safetensors` sidecar (`R2-23` fail-closed on declared sidecar + raw SHA-256 witness)."""
    return _read_capture_bundle(capture_json_path, keep_tensors=True)


def _read_capture_bundle(capture_json_path, *, keep_tensors):
    cpath = _pkg.Path(capture_json_path)
    raw_capture = cpath.read_bytes()
    root = Field(parse_json(raw_capture, cpath), f"{cpath}: $")
    meta = root.obj()
    verify_calibration_worlds(meta)
    meta["_opened_capture_bytes_sha256"] = _pkg.hashlib.sha256(raw_capture).hexdigest()
    del raw_capture
    meta.pop('_opened_router_vocabulary', None)
    if (token_modes := open_capture_router_modes(root, cpath)) is not None:
        meta['_opened_router_vocabulary'] = tuple(token_modes.items())
    st_rel = meta.get("activations_safetensors")
    explicit_sidecar_declared = isinstance(st_rel, str) and bool(st_rel.strip())
    st_path = capture_sidecar_path(cpath, meta)
    expected_sha = resolved_sidecar_sha256(meta, opened_sidecar=st_path, base_dir=cpath.parent)
    if not st_path.is_file():
        if explicit_sidecar_declared:
            raise FileNotFoundError(
                f"Capture bundle {cpath} explicitly declares activations_safetensors={st_rel!r}, "
                f"but sidecar file {st_path} does not exist (refusing silent fallback)."
            )
        if expected_sha:
            raise FileNotFoundError(
                f"Capture bundle {cpath} declares sidecar SHA-256 {expected_sha!r} without a `.safetensors` file "
                f"at {st_path} (refusing silent inline fallback)."
            )
        st_path = None

    tensors: Dict[str, torch.Tensor] = {}
    if st_path is not None:
        tensors, header_metadata, opened_sha256, tensor_digest = read_activation_sidecar(
            st_path, expected_sha, keep_tensors=keep_tensors, native_keys=_PAIR_ID_KEYS)
        ids = _pair_world_ids(meta, tensors, header_metadata)
        if ids is not None:
            meta["pair_trajectory_ids"] = ids
        meta["_opened_sidecar_bytes_sha256"] = opened_sha256
        meta["_opened_sidecar_path"] = str(st_path.resolve())
        meta["_opened_tensors_content_sha256"] = tensor_digest
    else:
        for key in ("_opened_sidecar_bytes_sha256", "_opened_sidecar_path", "_opened_tensors_content_sha256"):
            meta.pop(key, None)
        for l_str, rows in (meta.get("activations") or {}).items():
            tensors[f"activations.{l_str}"] = _pkg.torch.tensor(rows, dtype=_pkg.torch.float32)
        for l_str, rows in (meta.get("residuals") or {}).items():
            tensors[f"residuals.{l_str}"] = _pkg.torch.tensor(rows, dtype=_pkg.torch.float32)
    return meta, tensors


def _verify_preloaded_bundle_provenance(
    cpath: Path,
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
) -> dict:
    """Return the authoritative capture snapshot only if the supplied tensors belong to it."""
    raw_opened_sha = meta.get("_opened_sidecar_bytes_sha256")
    if not _pkg._is_valid_sha256_hex(raw_opened_sha):
        raise ValueError(
            "preloaded_bundle lacks verified `_opened_sidecar_bytes_sha256`; "
            "load via `load_capture_bundle` from a `.safetensors` sidecar so raw SHA-256 provenance is bound."
        )
    opened_sha = str(raw_opened_sha).strip().lower()

    disk_meta, _ = _read_capture_bundle(cpath, keep_tensors=False)
    if disk_meta.get("_opened_sidecar_bytes_sha256") != opened_sha:
        raise ValueError("preloaded_bundle sidecar SHA-256 mismatch with the current capture")
    opened_path = Path(disk_meta["_opened_sidecar_path"])
    for key in ("_opened_sidecar_path", "activations_safetensors"):
        if meta.get(key) and (cpath.parent / meta[key]).resolve() != opened_path:
            raise ValueError(f"preloaded_bundle {key} path mismatch with the current capture")
    expected = resolved_sidecar_sha256(meta, opened_sidecar=opened_path, base_dir=cpath.parent)
    if expected is not None and expected != opened_sha:
        raise ValueError(f"preloaded_bundle sidecar SHA-256 mismatch: expected {expected}, opened {opened_sha}")

    if _pair_world_ids(meta, tensors) != disk_meta.get("pair_trajectory_ids"):
        raise ValueError("preloaded_bundle sibling-pair world IDs differ from on-disk capture/sidecar")
    if row_trajectory_ids(meta) != row_trajectory_ids(disk_meta):
        raise ValueError("preloaded_bundle row_trajectory_ids mismatch with the current capture")
    if meta.get("_opened_capture_bytes_sha256") != disk_meta["_opened_capture_bytes_sha256"]:
        raise ValueError("preloaded_bundle capture JSON SHA-256 mismatch")
    if _pkg._compute_tensors_content_sha256(tensors) != disk_meta["_opened_tensors_content_sha256"]:
        raise ValueError("preloaded_bundle tensor digest mismatch with the verified sidecar bytes")
    return disk_meta


def _extract_top_vocab_basis(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    d: int,
    top_k: int = 96,
    *,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if "geometry.vocab_top_k_eigvecs" in tensors:
        V = tensors["geometry.vocab_top_k_eigvecs"].float()
        return V[: min(top_k, V.shape[0])]
    geom = meta.get("compiler_weight_geometry") or {}
    inline_v = geom.get("vocab_top_k_eigvecs")
    if inline_v:
        V = _pkg.torch.tensor(inline_v, dtype=_pkg.torch.float32)
        return V[: min(top_k, V.shape[0])]
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if named:
        mat = _pkg.torch.stack([_pkg.torch.tensor(v, dtype=_pkg.torch.float32) * norm_w for v in named.values()], dim=0)
        _, _, Vh = _pkg.torch.linalg.svd(mat, full_matrices=False)
        return Vh[: min(top_k, Vh.shape[0])]
    return _pkg.torch.zeros((0, d), dtype=_pkg.torch.float32)


def fit_sibling_pair_g_pair_whitener(
    tensors: Dict[str, torch.Tensor],
    layer: int,
    d: int,
    *, fit_trajs: set[int] | None = None, meta: dict | None = None, diagnostics: dict | None = None,
    excluded_pairs: Sequence[int] | set[int] = (),
) -> Tuple[Optional[torch.Tensor], int]:
    """Compute `G_pair = sum_p w_p d_p d_p^T` from `sibling_pairs.post_pos_mean.<L>` & `post_neg_mean.<L>` sidecar keys."""
    pos_k, neg_k = f"sibling_pairs.post_pos_mean.{layer}", f"sibling_pairs.post_neg_mean.{layer}"
    if pos_k not in tensors or neg_k not in tensors:
        if diagnostics is not None:
            diagnostics.update(status="absent", total_pairs=0, used_pairs=0)
        return None, 0
    pos_m, neg_m = tensors[pos_k].float(), tensors[neg_k].float()
    if pos_m.ndim != 2 or neg_m.shape != pos_m.shape or int(pos_m.shape[1]) != int(d):
        raise ValueError(
            f"Malformed sibling_pairs midpoint tensors for layer {layer}: pos={tuple(pos_m.shape)}, neg={tuple(neg_m.shape)}, d={d}"
        )
    n_pairs = int(pos_m.shape[0])
    keep, used = _fit_sibling_pair_indices(tensors, meta, n_pairs, fit_trajs, diagnostics, excluded_pairs)
    if not used:
        return (_pkg.torch.zeros((d, d)) if fit_trajs is None else None), 0
    w_t = tensors.get("sibling_pairs.world_weights")
    if w_t is not None and w_t.numel() != n_pairs:
        raise ValueError("sibling_pairs.world_weights must align with the pair rows")
    g_res = _pkg.compute_sibling_pair_midpoint_gram(
        pos_m[keep], neg_m[keep], world_weights=w_t.reshape(-1)[keep].float() if w_t is not None else None,
    )
    return g_res["g_pair"].to(dtype=_pkg.torch.float32), used
