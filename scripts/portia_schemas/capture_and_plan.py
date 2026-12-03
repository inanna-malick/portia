"""Metadata projections, not tensor loaders or a second implementation of the Rust DSL."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ._json import Field, read_json

from .sql_modes import SQL_MODES, resolve_mode_token_ids

_U32_MAX = 0xFFFF_FFFF
EXO_13_CHANNELS = frozenset("fork bash rewind msg_subagent msg_parent respond read rg edit commit escalate fold python".split())
WIRE_BANK_KEYS = frozenset({
    "Base", "ThinkingStance", "OrientTrunk", "Prefill:Schema", "Prefill:User", "Prefill:ToolObs",
    *(f"ExoRole:{role}" for role in ("coordinator", "spec_tester", "implementer", "reviewer")),
    *(f"{prefix}:{mode}" for prefix in ("ModePlan", "ModePayload")
      for mode in SQL_MODES),
    *(f"{prefix}:{channel}" for prefix in ("ExoPlan", "ExoPayload") for channel in EXO_13_CHANNELS),
})


def _is_wire_layer_key(key: object) -> bool:
    return (isinstance(key, str) and 1 <= len(key) <= 4 and key.isascii() and key.isdecimal()
            and (key == "0" or not key.startswith("0")) and int(key) < 1024)


def capture_sidecar_path(capture: Path, data: object) -> Path:
    name = Field(data).get("activations_safetensors", None).optional_text()
    return (capture.parent / (name if name and name.strip() else capture.name + ".activations.safetensors")).resolve()


def row_trajectory_ids(data: object) -> list[int]:
    return [item.uint(_U32_MAX) for item in Field(data).get("row_trajectory_ids", []).items()]


# Wire discriminants of DbProjectionOp and the underlying physical ArcTemplate.
_CALIBRATION_ARCS = {
    "dispatch": "dispatch_watermark",
    "receiving": "pallet_reconciliation",
    "billing": "bitemporal_billing",
    "billing_remittance": "bitemporal_billing",
    "cohort": "censored_cohort",
    "cohort_rollup": "censored_cohort",
    "rollup": "rollup_cleanup",
    "workspace": "governed_remediation",
    "workspace_directory": "governed_remediation",
    "transfer": "external_transfer",
}


def verify_calibration_worlds(data: object) -> None:
    """Validate Rust's full seed identities, short trajectory aliases and projected SQL receipts."""
    root = Field(data)
    if "calibration_worlds" not in root.obj():
        tape = root.get("operational_tape", None)
        if tape.value is not None and tape.get("schema_version", None).value == 2:
            Field(None, "$.calibration_worlds").fail("missing native v2 calibration root inventory")
        return
    receipts = root.get("calibration_worlds")
    roots, dimensions, baselines, materializations, episodes = {}, {}, {}, {}, set()
    for row in receipts.items():
        world = row.get("world_id").uint(_U32_MAX)
        seed = row.get("seed").uint()
        episode = row.get("episode_index").uint()
        if episode in episodes:
            row.get("episode_index").fail("duplicate calibration episode")
        episodes.add(episode)

        # Rust hashes serde_json::to_vec(&(WorldPartition::CalibrationTrain, seed)).
        digest = hashlib.sha256(f'["calibration_train",{seed}]'.encode("ascii")).digest()
        root_sha = row.get("root_sha256").text()
        if root_sha != digest.hex():
            row.get("root_sha256").fail("root digest differs from the calibration partition and seed")
        if world != (int.from_bytes(digest[:4], "little") | 0x8000_0000):
            row.get("world_id").fail("trajectory alias differs from the root digest")
        if roots.setdefault(world, root_sha) != root_sha:
            row.get("world_id").fail("independent calibration roots collide on a short trajectory ID")

        pack = row.get("pack").one_of(("original", "logbook", "journal", "docket", "registry", "ledger", "service"))
        count = row.get("operational_rows").uint(0xFFFF)
        if not count:
            row.get("operational_rows").fail("expected a nonzero row count")
        projection = row.get("projection_baseline")
        tag, payload = projection.variant()
        arc = row.get("arc").text()
        if _CALIBRATION_ARCS.get(tag) != arc:
            projection.fail("unknown projection or inconsistent canonical arc")
        shape = (pack, arc, count)
        if dimensions.setdefault(root_sha, shape) != shape:
            row.fail("one calibration root has conflicting pack, arc or operational row count")

        if not payload.obj():
            payload.fail("expected a populated projection baseline")
        payload_json = json.dumps(payload.obj(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        # Transfer cases preserve their full pinned baseline. All other interventions
        # in one physical projection family return to the same baseline.
        family = (root_sha, tag, payload_json if tag == "transfer" else None)
        baseline = (payload_json, row.get("pair_neutral_sha256").text())
        if baselines.setdefault(family, baseline) != baseline:
            projection.fail("conflicting pair-neutral baseline within a calibration projection family")
        for name in ("physical_sha256", "pair_neutral_sha256"):
            field = row.get(name)
            sql_digest = field.text()
            if len(sql_digest) != 64 or any(c not in "0123456789abcdef" for c in sql_digest):
                field.fail("expected a canonical SHA-256 digest")
            if materializations.setdefault(sql_digest, root_sha) != root_sha:
                field.fail("same physical SQL world declared in independent calibration folds")
    if not roots or set(row_trajectory_ids(data)) != roots.keys():
        receipts.fail("world receipts must cover exactly the captured row folds")


def sql_recipe(data: object) -> dict:
    """Project the canonical lowered-plan envelope to its checkpoint-bound SQL body."""
    root = Field(data)
    root.get("schema_version").one_of(("portia-circuit-plan-v2",))
    fields = {"schema_version", "placement", "topology", "domain_spec", "sidecar_bindings", "capture_stages", "circuit", "fitting", "bank_routing"}
    unknown = root.obj().keys() - fields
    if unknown:
        root.fail(f"unknown plan fields {sorted(unknown)}")
    if root.get("circuit", None).value is not None:
        root.get("circuit").fail("SQL has one recipe-derived circuit")
    root.get("placement").get("placement_kind").one_of(("dynamic_runtime_span",))
    topology = root.get("topology")
    key = topology.get("compatibility")
    key.get("canonical_model_family").text()
    for field in (key.get("checkpoint_config_sha256"), key.get("tokenizer_sha256")):
        if len(field.text()) != 64 or any(c not in "0123456789abcdef" for c in field.text()):
            field.fail("expected a canonical SHA-256 digest")
    key.get("compute_dtype").one_of(("bfloat16", "float16", "float32"))
    topology.get("tie_word_embeddings").boolean()
    topology.get("passthrough_rotary_dim").uint()
    topology.get("query_layout").one_of(("interleaved_output_gate","plain"))
    topology.get("rmsnorm_convention").one_of(("one_plus_offset","direct_weight"))
    for layer in topology.get("layer_attention_kinds").items():
        layer.one_of(("full_gqa", "gated_delta_net"))
    domain = root.get("domain_spec")
    domain.get("domain").one_of(("sql",))
    for obsolete in ("legacy_sql_plan", "schema_version", "circuit", "activations_safetensors_sha256", "sidecar_bytes_sha256", "sidecar_bindings"):
        if obsolete in domain.obj():
            domain.get(obsolete).fail("expected the canonical SQL recipe body")
    for receipt in root.get("sidecar_bindings", []).items():
        if not receipt.get("sidecar_rel_path").text().strip():
            receipt.fail("expected a nonempty sidecar path")
        for name in ("raw_safetensors_sha256", "logical_capture_sha256"):
            field = receipt.get(name)
            digest = field.text()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                field.fail("expected a canonical SHA-256 digest")
    if (policy := root.get("bank_routing", None)).value is not None:
        style = domain.get("turn_framing").get("kind").text()
        protocol = policy.get("protocol").one_of(("qwen_pre_think_with_plan", "qwen_post_think_direct"))
        if protocol != f"qwen_{style}":
            policy.fail("routing protocol and turn framing disagree")
        fields = ("steered_banks", "declared_base_passthrough_banks")
        declared = [item.text() for name in fields for item in policy.get(name).items()]
        if len(set(declared)) != len(declared):
            policy.fail("duplicate or conflicting SQL bank dispositions")
    if (fit := root.get("fitting", None)).value is not None:
        if policy.value is None:
            fit.fail("a SQL fitting program requires routing dispositions")
        packs = [p.text() for p in fit.get("required_packs").items()]
        if len(packs) != len(set(packs)) or not packs:
            fit.fail("expected distinct authored calibration pack names")
    return domain.obj()


def resolved_sidecar_sha256(data: object, *, opened_sidecar: Path | None = None,
                            base_dir: Path = Path(".")) -> str | None:
    """Reconcile witnesses for one activation file. Receipt paths are relative to the capture."""
    root = Field(data)
    nodes = [root]
    plan = root.get("lowered_circuit_plan", None)
    if plan.value is not None:
        nodes.append(plan)
    target = opened_sidecar
    if target is None and (name := root.get("activations_safetensors", None).optional_text()):
        target = base_dir / name
    if target is not None:
        target = target.resolve()
    fields = {'raw': [], 'logical': []}
    inferred_target = None
    for node in nodes:
        fields['raw'].extend(node.get(key, None) for key in ("sidecar_bytes_sha256", "activations_safetensors_sha256"))
        bindings = node.get("sidecar_bindings", [])
        matched = False
        for receipt in bindings.items():
            name = receipt.get("sidecar_rel_path", None).optional_text()
            if name is not None:
                if not name.strip():
                    receipt.fail("empty sidecar_rel_path")
                path = (base_dir / name).resolve()
                if target is None:
                    if inferred_target is not None and path != inferred_target:
                        receipt.fail("ambiguous sidecar receipts without an opened sidecar path")
                    inferred_target = path
                elif path != target:
                    continue
            raw = receipt.get("raw_safetensors_sha256")
            if not raw.text().strip():
                raw.fail("missing raw sidecar SHA-256")
            fields['raw'].append(raw)
            fields['logical'].append(receipt.get('logical_capture_sha256', None))
            matched = True
        if bindings.value and not matched:
            bindings.fail(f"no receipt matches activation sidecar {target}")
    resolved = {}
    for kind, witnesses in fields.items():
        witness_path = None
        for field in witnesses:
            if field.value is None:
                continue
            digest = field.text().strip().lower()
            if not digest:
                continue
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                field.fail(f"expected a 64-digit hexadecimal {kind} sidecar SHA-256")
            if kind in resolved and resolved[kind] != digest:
                field.fail(f"{kind} sidecar SHA-256 conflicts with {witness_path}")
            resolved[kind], witness_path = digest, field.path
    return resolved.get('raw')


@dataclass(frozen=True)
class CaptureObligation:
    obligation_id: str
    bank_name: str
    layer: int
    positive_prompt_indices: tuple[int, ...]
    negative_prompt_indices: tuple[int, ...]

    @classmethod
    def _read(cls, row: Field) -> CaptureObligation:
        return cls(row.get("obligation_id").text(), row.get("bank_name").text(), row.get("layer").uint(),
                   tuple(index.uint() for index in row.get("positive_prompt_indices").items()),
                   tuple(index.uint() for index in row.get("negative_prompt_indices").items()))


@dataclass(frozen=True)
class CaptureMetadata:
    model_family: str | None
    checkpoint_revision: str | None
    resolved_sidecar_sha256: str | None
    obligations: tuple[CaptureObligation, ...]
    row_trajectory_ids: tuple[int, ...]

    @classmethod
    def from_dict(cls, data: object, *, capture_path: Path | None = None) -> CaptureMetadata:
        verify_calibration_worlds(data)
        root = Field(data)
        rows = root.get("obligations", None)
        if capture_path is not None:
            open_capture_router_modes(root, capture_path)
        context = {} if capture_path is None else dict(opened_sidecar=capture_sidecar_path(capture_path, data),
                                                       base_dir=capture_path.parent)
        return cls(root.get("model_family", None).optional_text(), root.get("checkpoint_revision", None).optional_text(),
                   resolved_sidecar_sha256(data, **context), () if rows.value is None else tuple(
                       CaptureObligation._read(row) for row in rows.items()), tuple(row_trajectory_ids(data)))

    @classmethod
    def from_json_path(cls, path: str | Path) -> CaptureMetadata:
        return cls.from_dict(read_json(path), capture_path=Path(path))


@dataclass(frozen=True)
class TokenContrast:
    promote_token_id: int
    suppress_token_ids: tuple[int, ...]
    suppress_weight: float
    base_amp: float

    @classmethod
    def _read(cls, row: Field) -> TokenContrast:
        return cls(row.get("promote_token_id").uint(_U32_MAX),
                   tuple(token.uint(_U32_MAX) for token in row.get("suppress_token_ids").items()),
                   row.get("suppress_weight").number(), row.get("base_amp").number())


@dataclass(frozen=True)
class PayloadDiode(TokenContrast):
    fork_token_offset: int
    min_span_tokens: int

    @classmethod
    def _optional(cls, row: Field) -> PayloadDiode | None:
        if row.value is None:
            return None
        contrast = TokenContrast._read(row)
        offset = row.get("fork_token_offset").uint()
        minimum = row.get("min_span_tokens")
        span = minimum.uint()
        if offset >= span:
            minimum.fail("must include the declared fork token")
        return cls(**vars(contrast), fork_token_offset=offset, min_span_tokens=span)


@dataclass(frozen=True)
class InductionLedge(TokenContrast):
    name: str
    bank_name: str
    preceding_bank_name: str

    @classmethod
    def _read(cls, row: Field) -> InductionLedge:
        def bank(key: str) -> str:
            canonical = key + "_name"
            if key in row.obj() and canonical in row.obj():
                row.get(key).fail(f"duplicate of {canonical}")
            return row.get(key if key in row.obj() else canonical).text()

        contrast = TokenContrast._read(row)
        return cls(**vars(contrast), name=row.get("name", "").text(), bank_name=bank("bank"),
                   preceding_bank_name=bank("preceding_bank"))


@dataclass(frozen=True)
class PayloadDiodes:
    include_closers: bool
    base_payload_beta: float
    result_array_open_diode: PayloadDiode | None
    close_token_id: int

    @classmethod
    def _read(cls, row: Field) -> PayloadDiodes:
        return cls(row.get("include_closers").boolean(), row.get("base_payload_beta").number(),
                   PayloadDiode._optional(row.get("result_array_open_diode", None)),
                   row.get("close_token_id").uint(_U32_MAX))


@dataclass(frozen=True)
class ObligationDiode:
    obligation_id: str
    promote_starter: str
    suppress_starters: tuple[str, ...]
    base_amp: float

    @classmethod
    def _read(cls, row: Field) -> ObligationDiode:
        return cls(row.get("obligation_id").text(), row.get("promote_starter").text(),
                   tuple(item.text() for item in row.get("suppress_starters").items()), row.get("base_amp").number())


@dataclass(frozen=True)
class SentencePeriodDiode:
    promote_token_id: int
    newline_family_token_ids: tuple[int, ...]
    manager_subtract_scale: float
    base_amp: float

    @classmethod
    def _read(cls, row: Field) -> SentencePeriodDiode:
        return cls(row.get("promote_token_id").uint(_U32_MAX),
                   tuple(item.uint(_U32_MAX) for item in row.get("newline_family_token_ids").items()),
                   row.get("manager_subtract_scale").number(), row.get("base_amp").number())


def turn_framing(plan: object) -> dict:
    """Check the framing discriminator before an active solver reads its variant fields."""
    root = Field(plan)
    for key in ("wire_style", "step_zero_induction_ledges", "step_zero_obligation_diodes", "sentence_period_diode"):
        if key in root.obj():
            root.get(key).fail("unexpected flat framing field")
    if "readonly_plan_step0_diode" in root.get("payload_diodes").obj():
        root.get("payload_diodes").get("readonly_plan_step0_diode").fail("unexpected payload field")
    node = root.get("turn_framing")
    fields = node.obj()
    kind = node.get("kind").one_of(("pre_think_with_plan", "post_think_direct"))
    if kind == "post_think_direct":
        if fields.keys() != {"kind"}:
            node.fail("post_think_direct cannot contain plan-stage fields")
    else:
        node.get("step_zero_induction_ledges").items()
        node.get("step_zero_obligation_diodes").items()
        SentencePeriodDiode._read(node.get("sentence_period_diode"))
    return fields


@dataclass(frozen=True)
class PostThinkDirect:
    pass


@dataclass(frozen=True)
class PreThinkWithPlan:
    sentence_period_diode: SentencePeriodDiode
    step_zero_induction_ledges: tuple[InductionLedge, ...]
    step_zero_obligation_diodes: tuple[ObligationDiode, ...]
    readonly_plan_step0_diode: PayloadDiode | None

    @classmethod
    def _read(cls, node: Field) -> PreThinkWithPlan:
        return cls(SentencePeriodDiode._read(node.get("sentence_period_diode")),
                   tuple(InductionLedge._read(item) for item in node.get("step_zero_induction_ledges").items()),
                   tuple(ObligationDiode._read(item) for item in node.get("step_zero_obligation_diodes").items()),
                   PayloadDiode._optional(node.get("readonly_plan_step0_diode", None)))


@dataclass(frozen=True)
class LoweredCircuitPlan:
    target_layer: int
    aux_layer: int | None
    payload_diodes: PayloadDiodes
    shared_induction_ledges: tuple[InductionLedge, ...]
    turn_framing: PreThinkWithPlan | PostThinkDirect

    @classmethod
    def from_dict(cls, data: object) -> LoweredCircuitPlan:
        root = Field(sql_recipe(data), "$.domain_spec")
        framing = turn_framing(root.obj())
        recipe = (PreThinkWithPlan._read(root.get("turn_framing"))
                  if framing["kind"] == "pre_think_with_plan" else PostThinkDirect())
        aux = root.get("aux_layer", None)
        return cls(root.get("target_layer").uint(), None if aux.value is None else aux.uint(),
                   PayloadDiodes._read(root.get("payload_diodes")),
                   tuple(InductionLedge._read(item) for item in root.get("shared_induction_ledges", []).items()),
                   recipe)

    @classmethod
    def from_json_path(cls, path: str | Path) -> LoweredCircuitPlan:
        return cls.from_dict(read_json(path))

    def lookup_diode_or_ledge(self, name: str) -> PayloadDiode | ObligationDiode | InductionLedge | None:
        """Look up a payload field name, obligation ID or ledge name; absent on some tiers."""
        if name == "result_array_open_diode":
            return self.payload_diodes.result_array_open_diode
        for ledge in self.shared_induction_ledges:
            if ledge.name == name:
                return ledge
        framing = self.turn_framing
        if isinstance(framing, PreThinkWithPlan):
            if name == "readonly_plan_step0_diode":
                return framing.readonly_plan_step0_diode
            for ledge in framing.step_zero_induction_ledges:
                if ledge.name == name:
                    return ledge
            return next((item for item in framing.step_zero_obligation_diodes if item.obligation_id == name), None)
        return None


@dataclass(frozen=True)
class CartridgeManifestHeader:
    """Manifest metadata and bank names; intentionally do not retain the weight matrices."""

    model_id: str | None
    base_intermediate_size: int
    widened_slots: int
    banks: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: object) -> CartridgeManifestHeader:
        root = Field(data)
        banks = root.get("banks", {})
        for name in banks.obj():
            layers = banks.get(name)
            if name not in WIRE_BANK_KEYS:
                layers.fail("expected a canonical WireBankKey")
            for layer in layers.obj():
                entries = layers.get(layer)
                if not _is_wire_layer_key(layer):
                    entries.fail("expected a canonical decimal layer key in [0, 1024)")
                for slot in entries.items():
                    slot.get("slot_lo").uint()
                    slot.get("slot_hi").uint()
        return cls(root.get("model_id", None).optional_text(), root.get("base_intermediate_size").uint(),
                   root.get("widened_slots").uint(), tuple(banks.obj()))

    @classmethod
    def from_json_path(cls, path: str | Path) -> CartridgeManifestHeader:
        return cls.from_dict(read_json(path))


def partition_observed_starters(meta, rows, target):
    """Separate recorded target-token openings from all other physical lead tokens."""
    gold = meta.get("capture_row_token_ids") or meta.get("row_token_ids") or []
    if any(row >= len(gold) for row in rows):
        raise ValueError("Abstain opener is missing its recorded capture row token")
    return [i for i in rows if gold[i] == target], [i for i in rows if gold[i] != target]


def localized_abstain_openers(meta):
    """Map English-only induction prescriptions to localized, physically recorded opener rows."""
    decisions = meta.get("oracle_decisions", ())
    if "operational_tape" not in meta and not any("language" in d for d in decisions):
        return {}
    ledges = {"ModePlan:Abstain": "plan_abstain_refusal_step0",
              "ModePayload:Abstain": "payload_abstain_refusal_step0"}
    excluded = {name: set() for name in ledges.values()}
    banks = meta["capture_row_banks"]
    for decision in decisions:
        language = decision.get("language")
        if language not in {"en", "es", "fr", "ru", "zh", "ja", "id", "de"}:
            raise ValueError("operational decision requires its recorded ISO language")
        if language == "en" or decision["expected_mode"] != "Abstain":
            continue
        start, count = decision["router_row"], decision["capture_row_count"]
        if type(start) is not int or type(count) is not int or not 0 <= start < start + count <= len(banks):
            raise ValueError("localized Abstain decision has invalid physical row range")
        for row in range(start + 1, start + count):
            bank = banks[row]
            if bank in ledges and bank != banks[row - 1]:
                excluded[ledges[bank]].add(row)
    return excluded


def is_operational_capture(meta) -> bool:
    return "operational_tape" in meta or any("tape" in row for row in meta.get("oracle_decisions", ()))


def capture_requires_router_binding(meta) -> bool:
    return (is_operational_capture(meta) or "effective_tokenizer" in meta
            or "effective_tokenizer_sha256" in meta)


def _bound_capture_tokenizer_bytes(root: Field, capture: Path) -> bytes:
    """Open the exact sibling bound by Rust's TokenizerBinding."""
    filename = root.get("effective_tokenizer")
    name = filename.text()
    if not name or Path(name).name != name or name == capture.name:
        filename.fail("expected a sibling tokenizer filename")
    digest = root.get("effective_tokenizer_sha256")
    expected = digest.text()
    path = capture.with_name(name)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{filename.path}: cannot read bound tokenizer {path}") from exc
    if hashlib.sha256(data).hexdigest() != expected:
        digest.fail("published effective tokenizer checksum mismatch")
    return data


def exact_router_token_modes(tokenizer) -> dict[int, str]:
    vocab_size = tokenizer.get_vocab_size() if hasattr(tokenizer, "get_vocab_size") else len(tokenizer)
    resolved = resolve_mode_token_ids(tokenizer, vocab_size, require_all=True)
    return {token_id: mode for mode, token_id in resolved.items()}


def open_capture_router_modes(root: Field, capture: Path) -> dict[int, str] | None:
    """Derive the six router IDs from the same effective bytes verified at capture read."""
    meta = root.obj()
    if "router_mode_first_tokens" not in meta and not capture_requires_router_binding(meta):
        return None
    from tokenizers import Tokenizer

    data = _bound_capture_tokenizer_bytes(root, capture)
    try:
        tokenizer = Tokenizer.from_buffer(data)
    except Exception as exc:
        raise ValueError(f"{root.path}.effective_tokenizer: invalid tokenizer JSON") from exc
    return router_token_modes(root, exact_router_token_modes(tokenizer))


def router_token_modes(root: Field, expected: dict[int, str]) -> dict[int, str]:
    table = root.get("router_mode_first_tokens")
    modes = {}
    for key, value in table.obj().items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key or int(key) > 2**32 - 1:
            table.fail("expected decimal uint32 vocabulary token keys")
        modes[int(key)] = table.get(key).one_of(SQL_MODES)
    if len(modes) != len(SQL_MODES) or set(modes.values()) != set(SQL_MODES):
        table.fail("expected exactly one router token ID per typed SQL mode")
    if modes != expected:
        table.fail("router token IDs differ from the effective tokenizer's exact mode labels")
    return modes


def observed_disagreement(decision: Field, token_modes: dict[int, str], obligation_mode: str | None) -> bool:
    expected = decision.get("expected_mode").one_of(SQL_MODES)
    if obligation_mode is not None and expected != obligation_mode:
        decision.fail("expected_mode disagrees with its OrientTrunk obligation")
    ranked = [item.uint(2**32 - 1) for item in decision.get("raw_top_token_ids").items()]
    choice = decision.get("observed_choice")
    model_mode = token_modes.get(ranked[0]) if ranked else None
    if not ranked:
        physical_choice = {"kind": "missing_ranking"}
        agrees = None
    elif model_mode is None:
        physical_choice = {"kind": "other_token", "value": ranked[0]}
        agrees = False
    else:
        physical_choice = {"kind": "mode", "value": model_mode}
        agrees = model_mode == expected
    if choice.obj() != physical_choice or (ranked and model_mode is None and type(choice.obj().get("value")) is not int):
        choice.fail("typed choice differs from the unmasked vocabulary ranking")
    if decision.get("model_mode").optional_text() != model_mode or decision.get("model_agrees").value is not agrees:
        decision.fail("stored model mode or agreement differs from the unmasked ranking")
    return agrees is False
