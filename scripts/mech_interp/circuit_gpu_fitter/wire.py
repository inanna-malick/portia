"""Read the typed projection emitted by the Rust circuit planner."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from portia_schemas._json import Field, parse_json


def members(field: Field, required: set[str], optional: set[str] = frozenset()) -> None:
    keys = field.obj().keys()
    if required - keys or keys - required - optional:
        field.fail(
            f"missing fields {sorted(required - keys)}, unknown fields {sorted(keys - required - optional)}"
        )


def identifier(field: Field) -> str:
    value = field.text()
    if not value.strip():
        field.fail("expected a nonempty identifier")
    return value


def sha256(field: Field) -> str:
    value = field.text()
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        field.fail("expected a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True)
class Sidecar:
    path: Path
    digest: str

    @classmethod
    def read(cls, field: Field, *, capture: bool) -> Sidecar:
        required = {"path", "sha256", "logical_sha256"} if capture else {"path", "sha256"}
        members(field, required)
        path = Path(identifier(field.get("path")))
        if not path.is_absolute():
            field.get("path").fail("expected an absolute Rust-bound sidecar path")
        if capture:
            sha256(field.get("logical_sha256"))  # Rust validates its canonical f64 logical digest.
        return cls(path, sha256(field.get("sha256")))


@dataclass(frozen=True)
class Selectors:
    fit_positive: tuple[int, ...]
    fit_negative: tuple[int, ...]
    fit_background: tuple[int, ...]
    guard_positive: tuple[int, ...]
    guard_negative: tuple[int, ...]
    guard_background: tuple[int, ...]

    @classmethod
    def read(cls, field: Field, *, separate_role_arrays=False) -> Selectors:
        members(field, set(cls.__annotations__))
        rows = {}
        for key in cls.__annotations__:
            selected = tuple(item.uint() for item in field.get(key).items())
            if len(set(selected)) != len(selected):
                field.get(key).fail("duplicate physical row index")
            rows[key] = selected
        if separate_role_arrays:
            # Each relational role indexes a different physical matrix.
            for role in ("positive", "negative", "background"):
                if set(rows[f"fit_{role}"]) & set(rows[f"guard_{role}"]):
                    field.fail(f"fit and guard {role} rows overlap")
            return cls(**rows)
        fit = set().union(*(v for k, v in rows.items() if k.startswith("fit_")))
        guard = set().union(*(v for k, v in rows.items() if k.startswith("guard_")))
        if fit & guard:
            field.fail("fit and guard physical row selectors overlap")
        for fold in ("fit", "guard"):
            if set(rows[f"{fold}_positive"]) & (
                set(rows[f"{fold}_negative"]) | set(rows[f"{fold}_background"])
            ):
                field.fail(f"positive and negative/background rows overlap in {fold}")
        return cls(**rows)


def tensor_names(field: Field) -> dict[str, str]:
    return {key: identifier(field.get(key)) for key in field.obj()}


@dataclass(frozen=True)
class Stage:
    key: str
    layer: int
    kernel: Field
    inputs: dict[str, str]
    outputs: dict[str, str]
    selectors: Selectors

    @classmethod
    def read(cls, field: Field) -> Stage:
        k = field.get("kernel")
        kind = identifier(k.get("kind"))
        req_keys = {"key", "layer", "kernel", "inputs", "outputs"} if kind == "micro_probe" else {
            "key", "layer", "kernel", "inputs", "outputs", "selectors",
        }
        opt_keys = {"selectors"} if kind == "micro_probe" else frozenset()
        members(field, req_keys, opt_keys)
        inputs, outputs = tensor_names(field.get("inputs")), tensor_names(field.get("outputs"))
        if not outputs or len(set(outputs.values())) != len(outputs):
            field.get("outputs").fail("expected distinct named stage outputs")
        if "selectors" in field.obj() and field.get("selectors").value is not None:
            selectors = Selectors.read(
                field.get("selectors"), separate_role_arrays=(kind == "nope_relational_bridge")
            )
        else:
            selectors = Selectors((), (), (), (), (), ())
        return cls(
            identifier(field.get("key")),
            field.get("layer").uint(2**32 - 1),
            k,
            inputs,
            outputs,
            selectors,
        )


def stage_requires_model(stage: Stage) -> bool:
    """Return True when `stage` reads weights or forwards from the installed physical checkpoint."""
    k = stage.kernel
    kind = k.get("kind").text()
    if kind in {"laminar_transport", "nope_relational_bridge", "micro_probe", "ov_cotangent_pullback"}:
        return True
    if "w_u_top_basis" in stage.inputs:
        return False
    if "protect_w_u_top" in k.obj() and k.get("protect_w_u_top").value is not None:
        pw = k.get("protect_w_u_top").value
        if isinstance(pw, bool):
            return pw
        if isinstance(pw, int) and pw >= 0:
            return pw > 0
        k.get("protect_w_u_top").fail("protect_w_u_top must be a boolean or nonnegative integer")
    return kind in {
        "nullsafe_deficit_pedal",
        "ran_intersection_svd",
        "skew_judo_2slot",
        "heterodyne_2port",
    }


@dataclass(frozen=True)
class FitRequest:
    raw_sha256: str
    installed_substrate_sha256: str | None
    mode: str
    checkpoint: dict
    capture: Sidecar | None
    supplemental: Sidecar | None
    operands: Sidecar | None
    recurrent_shutter_request: Sidecar | None
    micro_probe: dict | None
    vram_probe_sha256: str | None
    stages: tuple[Stage, ...]

    @property
    def requires_model(self) -> bool:
        return (
            self.micro_probe is not None
            or self.vram_probe_sha256 is not None
            or any(stage_requires_model(s) for s in self.stages)
        )

    @classmethod
    def open(cls, path: Path) -> FitRequest:
        raw = path.read_bytes()
        root = Field(parse_json(raw, path))
        members(
            root,
            {"schema_version", "compilation_mode", "plan_sha256", "checkpoint", "stages"},
            {
                "capture",
                "supplemental",
                "operands",
                "recurrent_shutter_request",
                "micro_probe",
                "vram_probe_sha256",
                "source_sha256",
                "installed_substrate_sha256",
                "fit_knobs",
                "fit_knobs_sha256",
            },
        )
        root.get("schema_version").one_of({"portia-circuit-fit-request-v1"})
        mode = root.get("compilation_mode").one_of({"wind_tunnel_rapid", "release_sealed"})
        sha256(root.get("plan_sha256"))
        if "fit_knobs_sha256" in root.obj():
            sha256(root.get("fit_knobs_sha256"))
        if ("fit_knobs" in root.obj()) != ("fit_knobs_sha256" in root.obj()):
            root.fail("fit controls and their Rust-bound digest must occur together")
        if "fit_knobs" in root.obj():
            knobs = root.get("fit_knobs")
            if mode != "wind_tunnel_rapid":
                knobs.fail("fit controls require wind_tunnel_rapid")
            members(knobs, {"leaves", "operations"})
            for owner, fields in (
                ("leaves", {"angle_rad", "target_margin", "interference_tolerance"}),
                ("operations", {"angle_rad", "ridge", "target_margin"}),
            ):
                entries = knobs.get(owner)
                for key in entries.obj():
                    settings = entries.get(key)
                    members(settings, set(), fields)
                    for name in settings.obj():
                        settings.get(name).number()
        if "source_sha256" in root.obj():
            sha256(root.get("source_sha256"))
        checkpoint = root.get("checkpoint")
        members(checkpoint, {"compatibility", "revision"})
        identifier(checkpoint.get("revision"))
        compat = checkpoint.get("compatibility")
        members(
            compat,
            {"canonical_model_family", "checkpoint_config_sha256", "tokenizer_sha256", "compute_dtype"},
            {"git_tree_digest"},
        )
        identifier(compat.get("canonical_model_family"))
        sha256(compat.get("checkpoint_config_sha256"))
        sha256(compat.get("tokenizer_sha256"))
        compat.get("compute_dtype").one_of({"float32", "float16", "bfloat16"})
        stages = tuple(Stage.read(f) for f in root.get("stages").items())
        installed = (
            sha256(root.get("installed_substrate_sha256"))
            if ("installed_substrate_sha256" in root.obj() and root.get("installed_substrate_sha256").value is not None)
            else None
        )
        shutter_field = root.get("recurrent_shutter_request", None)
        shutter_req = None if shutter_field.value is None else Sidecar.read(shutter_field, capture=False)
        if shutter_req is not None and installed is None:
            root.fail("recurrent_shutter_request requires installed_substrate_sha256")

        mp_field = root.get("micro_probe", None)
        if mp_field.value is not None:
            from .stage_forward.micro_probe import parse_micro_probe_spec

            micro_probe = parse_micro_probe_spec(mp_field)
        else:
            micro_probe = None

        vp_field = root.get("vram_probe_sha256", None)
        vram_probe_sha = None if vp_field.value is None else sha256(vp_field)

        cap_field = root.get("capture", None)
        has_inline_probe = (
            micro_probe is not None
            or vram_probe_sha is not None
            or any(s.kernel.get("kind").text() == "micro_probe" for s in stages)
        )
        if cap_field.value is None and not has_inline_probe:
            root.fail("missing fields ['capture'], unknown fields []")
        capture = None if cap_field.value is None else Sidecar.read(cap_field, capture=True)

        needs_model = (
            micro_probe is not None
            or vram_probe_sha is not None
            or any(stage_requires_model(s) for s in stages)
        )
        if installed is None and needs_model:
            root.fail("checkpoint-consuming fit requires installed_substrate_sha256")
        keys = [s.key for s in stages]
        names = [name for s in stages for name in s.outputs.values()]
        if not stages or len(set(keys)) != len(keys) or len(set(names)) != len(names):
            root.get("stages").fail("expected nonempty stages with unique stage and output keys")
        extra = root.get("supplemental", None)
        op_field = root.get("operands", None)
        return cls(
            hashlib.sha256(raw).hexdigest(),
            installed,
            mode,
            checkpoint.obj(),
            capture,
            None if extra.value is None else Sidecar.read(extra, capture=False),
            None if op_field.value is None else Sidecar.read(op_field, capture=False),
            shutter_req,
            micro_probe,
            vram_probe_sha,
            stages,
        )
