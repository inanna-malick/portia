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
        members(field, {"key", "layer", "kernel", "inputs", "outputs", "selectors"})
        k = field.get("kernel")
        identifier(k.get("kind"))
        inputs, outputs = tensor_names(field.get("inputs")), tensor_names(field.get("outputs"))
        if not outputs or len(set(outputs.values())) != len(outputs):
            field.get("outputs").fail("expected distinct named stage outputs")
        return cls(
            identifier(field.get("key")),
            field.get("layer").uint(2**32 - 1),
            k,
            inputs,
            outputs,
            Selectors.read(field.get("selectors"), separate_role_arrays=k.get("kind").text() == "nope_relational_bridge"),
        )


@dataclass(frozen=True)
class FitRequest:
    raw_sha256: str
    installed_substrate_sha256: str | None
    mode: str
    checkpoint: dict
    capture: Sidecar
    supplemental: Sidecar | None
    operands: Sidecar | None
    stages: tuple[Stage, ...]

    @classmethod
    def open(cls, path: Path) -> FitRequest:
        raw = path.read_bytes()
        root = Field(parse_json(raw, path))
        members(
            root,
            {"schema_version", "compilation_mode", "plan_sha256", "checkpoint", "capture", "stages"},
            {"supplemental", "operands", "source_sha256", "installed_substrate_sha256", "fit_knobs", "fit_knobs_sha256"},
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
            if "installed_substrate_sha256" in root.obj()
            else None
        )
        if installed is None and any(
            s.kernel.get("kind").value in {"laminar_transport", "nope_relational_bridge"} for s in stages
        ):
            root.fail("checkpoint-consuming fit requires installed_substrate_sha256")
        keys = [s.key for s in stages]
        names = [name for s in stages for name in s.outputs.values()]
        if not stages or len(set(keys)) != len(keys) or len(set(names)) != len(names):
            root.get("stages").fail("expected nonempty stages with unique stage and output keys")
        extra = root.get("supplemental", None)
        return cls(
            hashlib.sha256(raw).hexdigest(),
            installed,
            mode,
            checkpoint.obj(),
            Sidecar.read(root.get("capture"), capture=True),
            None if extra.value is None else Sidecar.read(extra, capture=False),
            Sidecar.read(root.get("operands"), capture=False) if "operands" in root.obj() else None,
            stages,
        )
