from __future__ import annotations

from .. import bundle_io as _pkg
from . import Any, Sequence, dataclass, pa, torch


BUNDLE_SCHEMA_VERSION: str = "portia-exo-bundle-v2.3"

ANCHORS_FILENAME: str = "anchors.parquet"
EXPERT_FIRES_FILENAME: str = "expert_fires.parquet"
ATTN_SPANS_FILENAME: str = "attn_spans.parquet"
STATES_FILENAME: str = "states.safetensors"
GENERATION_MANIFEST_FILENAME: str = "generation_manifest.json"
D1_LOCK_FILENAME: str = ".d1.lock"
GENERATIONS_DIRNAME: str = "generations"
CURRENT_SYMLINK_NAME: str = "current"
REQUIRED_MEMBER_FILENAMES: tuple[str, ...] = (
    ANCHORS_FILENAME,
    ATTN_SPANS_FILENAME,
    EXPERT_FIRES_FILENAME,
    STATES_FILENAME,
)
MIN_RETAINED_GENERATIONS: int = 4
MIN_GENERATION_PRUNE_AGE_SECS: float = 60.0
_RESOLVE_CURRENT_MAX_ATTEMPTS: int = 3
_UNCACHED_HASH_MAX_TOTAL_BYTES: int = 32 * 1024 * 1024
_SHA256_STREAM_CHUNK_BYTES: int = 64 * 1024

VALID_ARMS: tuple[str, ...] = ("stock", "sham", "patch", "exomonad")
VALID_ANCHOR_KINDS: tuple[str, ...] = (
    "turn_open_think",
    "cot_mid_realization",
    "cot_end_handoff",
    "code_fence_hinge",
    "post_probe_digest",
    "command_head",
    "subcommand_head",
)
PHENOMENON_VAULT_ANCHOR_KINDS: tuple[str, ...] = (
    "opcode_cursor",
    "k_div_pre_cursor",
    "k_div",
)
ALL_BUNDLE_ANCHOR_KINDS: tuple[str, ...] = VALID_ANCHOR_KINDS + PHENOMENON_VAULT_ANCHOR_KINDS
GLOBAL_HUB_LAYERS: frozenset[int] = frozenset({5, 11, 17, 23})
TOP_K_EXPERTS_FIXED_WIDTH: int = 8
PAD_EXPERT_ID_U8: int = 255
DEFAULT_INKLING_HIDDEN_SIZE: int = 2304

_LEGACY_26_ANCHORS_FIELDS: list[pa.Field] = [
    pa.field("anchor_id", pa.int64(), nullable=False),
    pa.field("parent_anchor_id", pa.int64(), nullable=True),
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("task_id", pa.string(), nullable=False),
    pa.field("arm", pa.string(), nullable=False),
    pa.field("habitat", pa.string(), nullable=False),
    pa.field("actor_id", pa.string(), nullable=False),
    pa.field("role_stance", pa.string(), nullable=False),
    pa.field("turn_seq", pa.int32(), nullable=False),
    pa.field("anchor_kind", pa.string(), nullable=False),
    pa.field("tok_idx", pa.int32(), nullable=False),
    pa.field("channel", pa.string(), nullable=False),
    pa.field("exit_code", pa.int32(), nullable=True),
    pa.field("mutated", pa.bool_(), nullable=True),
    pa.field("bounced", pa.bool_(), nullable=False),
    pa.field("kv_tokens", pa.int32(), nullable=False),
    pa.field("orient_entropy_nats", pa.float32(), nullable=True),
    pa.field("opcode_margin_logits", pa.float32(), nullable=True),
    pa.field("v41_whitened_max_lag4_cos", pa.float32(), nullable=True),
    pa.field("h0_pass", pa.bool_(), nullable=True),
    pa.field("payload_preview", pa.string(), nullable=False),
    pa.field("obs_preview", pa.string(), nullable=False),
    pa.field("actor_path", pa.string(), nullable=True),
    pa.field("route_score_domain", pa.string(), nullable=True),
    pa.field("emitted_token_id", pa.int32(), nullable=True),
    pa.field("phenomenon_tag", pa.string(), nullable=True),
]
LEGACY_26_ANCHORS_ARROW_SCHEMA: pa.Schema = pa.schema(_LEGACY_26_ANCHORS_FIELDS)

LEGACY_28_ANCHORS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        *_LEGACY_26_ANCHORS_FIELDS,
        pa.field("repo_slug", pa.string(), nullable=True),
        pa.field("trajectory_role", pa.string(), nullable=True),
    ]
)

ANCHORS_ARROW_SCHEMA = LEGACY_28_ANCHORS_ARROW_SCHEMA.append(pa.field("capture_provenance", pa.string()))

EXPERT_FIRES_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("anchor_id", pa.int64(), nullable=False),
        pa.field("visit_idx", pa.uint8(), nullable=False),
        pa.field("layer", pa.uint8(), nullable=False),
        pa.field(
            "top8_ids",
            pa.list_(pa.field("item", pa.uint8(), nullable=False), TOP_K_EXPERTS_FIXED_WIDTH),
            nullable=False,
        ),
        pa.field(
            "top8_weights",
            pa.list_(pa.field("item", pa.float32(), nullable=False), TOP_K_EXPERTS_FIXED_WIDTH),
            nullable=False,
        ),
    ]
)

ATTN_SPANS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("anchor_id", pa.int64(), nullable=False),
        pa.field("visit_idx", pa.uint8(), nullable=False),
        pa.field("head_id", pa.uint8(), nullable=False),
        pa.field("span_kind", pa.string(), nullable=False),
        pa.field("attn_mass", pa.float32(), nullable=False),
    ]
)


def normalize_anchor_kind(raw: str) -> str:
    """Normalize `ExoAnchorKind` / Phenomenon Vault wire strings (`ALL_BUNDLE_ANCHOR_KINDS`)."""
    val = str(raw).strip().lower()
    if val == "post_probe_turn":
        return "post_probe_digest"
    if val not in _pkg.ALL_BUNDLE_ANCHOR_KINDS:
        raise ValueError(f"Invalid anchor_kind {raw!r}; expected one of {_pkg.ALL_BUNDLE_ANCHOR_KINDS}")
    return val


def normalize_arm_name(raw: str) -> str:
    """Validate `arm` string strictly against `stock | sham | patch | exomonad` (`1:1` with `D1ExperimentArm::from_str`)."""
    val = str(raw).strip().lower()
    if val == "exo_monad":
        return "exomonad"
    if val not in _pkg.VALID_ARMS:
        raise ValueError(f"Invalid arm {raw!r}; expected one of {_pkg.VALID_ARMS}")
    return val


def normalize_trajectory_role(raw: str | None) -> str:
    """Normalize `TrajectoryRole` wire strings (`primary | cf_baseline | cf_sibling:<u32>`)."""
    if raw is None:
        return "primary"
    val = str(raw).strip().lower()
    if val in ("", "primary", "primary_episode"):
        return "primary"
    if val in ("cf_baseline", "counterfactual_baseline"):
        return "cf_baseline"
    if val.startswith("cf_sibling:"):
        tail = val[len("cf_sibling:") :]
        if tail.isdigit():
            idx = int(tail)
            if 0 <= idx < (1 << 32):
                return f"cf_sibling:{idx}"
        raise ValueError(f"Invalid sibling_idx in trajectory_role {raw!r}")
    raise ValueError(
        f"Invalid trajectory_role {raw!r}; expected primary, cf_baseline, or cf_sibling:<u32>"
    )


def normalize_repo_slug(raw: Any) -> str | None:
    """Validate optional `RepoSlug` matching `portia_core::RepoSlug::try_new`."""
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if not norm:
        return None
    if len(norm) > 160 or not all(
        ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in "-_./" for ch in norm
    ):
        raise ValueError(f"Invalid repo_slug {raw!r}")
    return norm


def pad_or_trim_top8(
    expert_ids: Sequence[int],
    expert_weights: Sequence[float],
) -> tuple[list[int], list[float]]:
    """Normalize router top-k indices and weights to exact `fixed_size_list[8]` (`255` / `0.0` right-padded)."""
    if len(expert_ids) != len(expert_weights):
        raise ValueError(
            f"expert_ids length ({len(expert_ids)}) != expert_weights length ({len(expert_weights)})"
        )
    ids_out = [int(i) for i in expert_ids[:_pkg.TOP_K_EXPERTS_FIXED_WIDTH]]
    w_out = [float(w) for w in expert_weights[:_pkg.TOP_K_EXPERTS_FIXED_WIDTH]]
    for eid in ids_out:
        if not 0 <= eid <= 255:
            raise ValueError(f"expert_id {eid} out of uint8 range 0..255")
    while len(ids_out) < _pkg.TOP_K_EXPERTS_FIXED_WIDTH:
        ids_out.append(_pkg.PAD_EXPERT_ID_U8)
        w_out.append(0.0)
    return ids_out, w_out


@dataclass(slots=True)
class AnchorRecord:
    """Single row in `anchors.parquet` (`anchor_id` indexes row `0..N-1` of `states.safetensors`)."""

    anchor_id: int
    parent_anchor_id: int | None
    run_id: str
    task_id: str
    arm: str
    habitat: str
    actor_id: str = "root"
    role_stance: str = "implementer"
    turn_seq: int = 0
    anchor_kind: str = "turn_open_think"
    tok_idx: int = 0
    channel: str = "content_text"
    exit_code: int | None = None
    mutated: bool | None = None
    bounced: bool = False
    kv_tokens: int = 0
    orient_entropy_nats: float | None = None
    opcode_margin_logits: float | None = None
    v41_whitened_max_lag4_cos: float | None = None
    h0_pass: bool | None = None
    payload_preview: str = ""
    obs_preview: str = ""
    actor_path: str | None = None
    route_score_domain: str | None = None
    emitted_token_id: int | None = None
    phenomenon_tag: str | None = None
    repo_slug: str | None = None
    trajectory_role: str = "primary"
    capture_provenance: dict[str, Any] | None = None


@dataclass(slots=True)
class ExpertFireRecord:
    """Single `(anchor_id, visit_idx, layer)` router top-8 row in `expert_fires.parquet`."""

    anchor_id: int
    visit_idx: int
    layer: int
    top8_ids: list[int]
    top8_weights: list[float]


@dataclass(slots=True)
class AttnSpanRecord:
    """Single `(anchor_id, visit_idx, head_id, span_kind)` Global-hub row in `attn_spans.parquet`."""

    anchor_id: int
    visit_idx: int
    head_id: int
    span_kind: str
    attn_mass: float


@dataclass(slots=True)
class QueriedAnchorTensors:
    """Zero-copy mmap slice result from `query_anchor_tensors`."""

    anchor_ids: torch.Tensor
    site_visits: torch.Tensor
    tensors: dict[str, torch.Tensor]
    anchors_table: pa.Table
    elapsed_ms: float

    @property
    def mlp_in(self) -> torch.Tensor:
        return self.tensors["mlp_in"]

    @property
    def resid_post(self) -> torch.Tensor:
        return self.tensors["resid_post"]

    def __getitem__(self, key: str) -> Any:
        if key == "anchor_ids":
            return self.anchor_ids
        if key == "site_visits":
            return self.site_visits
        if key == "anchors_table":
            return self.anchors_table
        if key == "elapsed_ms":
            return self.elapsed_ms
        return self.tensors[key]
