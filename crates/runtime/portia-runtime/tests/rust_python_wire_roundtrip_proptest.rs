//! Persistent-pipe bidirectional `Rust <-> Python` domain-deserialization `proptest` suite
//! (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-06`, `ADR-08`, `ADR-09`, `ADR-10`, `ADR-12`, `ADR-15`).
//!
//! Spawns **one** warm `.venv/bin/python` child process (`resolve_default_worker_python`) across
//! all property cases and validates every wire payload through:
//! 1. Strict `pydantic.BaseModel` (`ConfigDict(extra="forbid")`) schemas with zero dict pass-through,
//! 2. Production Python domain parsers in `scripts/worker_common/banks.py`,
//!    `scripts/worker_common/grammar.py`, `scripts/inkling_lab/bundle_io.py`,
//!    `scripts/inkling_lab/capture_runner.py`, `scripts/inkling_lab/patch_eval.py`,
//!    `scripts/inkling_worker/sidecar_banks.py`, `scripts/inkling_worker/engine.py`, and
//!    `scripts/inkling_worker/batching/{step_batcher,blob_store}.py`,
//! 3. Attribute-by-attribute Python reconstruction re-deserialized back into Rust domain types.

use portia_arch::model_identity::{resolve_default_worker_python, RuntimeProvenance};
use portia_core::coords::proptest_support::{
    arb_capture_spec_manifest, arb_cartridge_bank, arb_collar4_splice_wire_spec,
    arb_d1_anchor_kind, arb_d1_experiment_arm, arb_exo_channel, arb_exo_deflated_siblings_reply,
    arb_exo_deflated_siblings_request, arb_exo_isa_turn_output, arb_exo_isa_turn_request_spec,
    arb_exo_patchable_token_id, arb_exo_role_envelope, arb_exo_role_stance, arb_exo_splice_regime,
    arb_framed_wire_tokens, arb_hostile_json_string, arb_hostile_tml_string, arb_loop_site_coord,
    arb_non_base_cartridge_bank, arb_patch_eval_spec_manifest, arb_plain_bpe_tokens,
    arb_route_score_domain, arb_tml_reasoning_effort, arb_wire_bank_key,
};
use portia_core::coords::{
    CapturedLayerState, ExoPatchableTokenId, LayerIndex, LayerMap, LoopSiteCoord, SiteMap,
    VisitStepIndex,
};
use portia_core::exo::{
    CaptureSpecManifest, Collar4SpliceWireSpec, D1AnchorKind, D1ExperimentArm, ExoAnchorKind,
    ExoChannel, ExoIsaBranchSpec, ExoRoleEnvelope, ExoSpliceReceipt, FramedWireTokens, KvSlotId,
    NamedTokenSpan, PatchEvalSpecManifest, InklingPlainBpeTokens, ReplaySuffixSpan, RouteScoreDomain,
    SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec, INKLING_NATURAL_VOCAB_LIMIT,
    INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER,
};
use portia_core::provenance::{
    CheckpointCompatibilityKey, ComputeDtype, MeasuredWorkerHello, QueryLayout,
    RmsNormWeightConvention,
};
use portia_core::relay::protocol::inkling_exo_isa::{
    compute_lane_basis_sha256, ExoDeflatedTurnInterventionSpec, InklingDiscoveryArm,
};
use portia_core::relay::protocol::{
    Bf16LayerForwardInspection, CausalSwapArmWireResult, DeflatedSiblingsWireReply,
    DeflatedSiblingsWireRequest, DirectionalDonorSwapWireSummary, GenerateRawTokensBatchReply,
    GenerateRawTokensBatchRequest, GenerateRawTokensReply, GenerateRawTokensRequest,
    GenerationStopReason, InspectBf16ForwardReply, InspectBf16ForwardRequest, LayerHookPoint,
    QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenPairwiseCursorRecord, QwenPinSubspaceSpec, QwenPrefixSpanSpec,
    QwenSiblingLaneOutput, QwenSiblingTurnSpec, SiblingPairVerdictKind, TopTokenLogit,
    VerifyCausalForkSwapReply, VerifyCausalForkSwapRequest, WhitenerArtifactRef,
};
use portia_core::relay::{GrammarCartridgeSpec, NonEmptyLiterals, RelayPhase};
use portia_core::{
    CartridgeBank, ExoRoleStance, ExoSpliceRegime, NormalizedWireChunk, Mode,
    NonBaseCartridgeBank, PenOwner, WireBankKey,
};
use portia_runtime::stdio_client::SpanBatchMemberOutcome;
use portia_runtime::{WorkerRequest, WorkerResponse};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const PYTHON_CODEC_DRIVER: &str = r#"
import json
import math
import os
from pathlib import Path
import sys
import importlib.util
from typing import Annotated, Any, Literal, Union

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SCRIPTS_DIR = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SCRIPTS_DIR))

# Register lightweight package roots so we import the exact production Python modules directly
# without pulling in unrelated FastAPI/Uvicorn/datasets side-effects from package __init__.py files.
for pkg_name, rel_dir in (
    ("worker_common", "worker_common"),
    ("inkling_lab", "inkling_lab"),
    ("inkling_worker", "inkling_worker"),
    ("inkling_worker.batching", "inkling_worker/batching"),
):
    spec = importlib.util.spec_from_file_location(pkg_name, SCRIPTS_DIR / rel_dir / "__init__.py")
    sys.modules[pkg_name] = importlib.util.module_from_spec(spec)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)

import worker_common.banks as banks
import worker_common.grammar as grammar
import inkling_lab.bundle_io as bundle_io
import inkling_lab.capture_runner as capture_runner
import inkling_lab.patch_eval as patch_eval
import inkling_worker.sidecar_banks as sidecar_banks
import inkling_worker.engine as engine
import inkling_worker.batching.blob_store as blob_store
import inkling_worker.batching.step_batcher as step_batcher

JsonNum = Union[StrictFloat, StrictInt]


def _strict_unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r}")
        out[k] = v
    return out


class _MockLiteralTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False, split_special_tokens: bool = True) -> list[int]:
        return [min(199_997, max(0, b)) for b in text.encode("utf-8")[:16]]


_MOCK_TOK = _MockLiteralTokenizer()

_ROLE_STR_TO_TAG: dict[str, str] = {
    "user": "<|message_user|>",
    "model": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
    "child": "<|message_child|>",
    "parent": "<|message_parent|>",
}
_ROLE_OPENERS_MAP: dict[str, int] = dict(engine._TML_ROLE_OPENERS)
_ROLE_TID_TO_STR: dict[int, str] = {
    _ROLE_OPENERS_MAP[tag]: name for name, tag in _ROLE_STR_TO_TAG.items()
}


def _parse_and_reemit_bank(raw: Any, *, forbid_base: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Expected string CartridgeBank wire key, got {raw!r}")
    if raw != raw.strip():
        raise ValueError(f"Non-canonical whitespace in bank wire key {raw!r}")
    canon = banks.canonical_manifest_bank(raw)
    if canon != raw:
        raise ValueError(f"Non-canonical CartridgeBank wire key {raw!r} (canon={canon!r})")
    if forbid_base and canon == banks.BASE_BANK:
        raise ValueError("CartridgeBank::Base is forbidden in NonBaseCartridgeBank")
    return str(canon)


def _parse_and_reemit_site(raw: Any, *, enforce_topology: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Expected string LoopSiteCoord, got {raw!r}")
    topo = banks.INKLING_2_MINI_3PASS if enforce_topology else None
    site: banks.LoopSiteKey = banks.parse_canonical_site_key(raw, topology=topo)
    if enforce_topology:
        step = banks.coord_to_visit_step(site, banks.INKLING_2_MINI_3PASS)
        inv = banks.visit_step_to_coord(step, banks.INKLING_2_MINI_3PASS)
        cache_idx = banks.visit_to_cache_idx(step, banks.INKLING_2_MINI_3PASS)
        if inv != site or not (0 <= cache_idx < banks.INKLING_2_MINI_TOTAL_VISITS):
            raise ValueError(f"Topology bijection failed for {site!r}")
    rebuilt = site.to_canonical_wire_key()
    if rebuilt != raw:
        raise ValueError(f"Non-canonical LoopSiteCoord {raw!r} != {rebuilt!r}")
    return rebuilt


def _parse_and_reemit_channel(raw: Any) -> str:
    if not isinstance(raw, str) or raw not in banks.EXO_13_CHANNELS:
        raise ValueError(f"Invalid ExoChannel {raw!r}")
    tid = engine.EXO_CHANNEL_TOKEN_IDS[raw]
    rebuilt = engine.EXO_TOKEN_ID_TO_CHANNEL[tid]
    if rebuilt != raw:
        raise ValueError(f"Channel token bijection mismatch: {raw!r} != {rebuilt!r}")
    return str(rebuilt)


def _parse_and_reemit_role_stance(raw: Any) -> str:
    if not isinstance(raw, str) or ":" in raw or raw != raw.strip():
        raise ValueError(f"Invalid ExoRoleStance {raw!r}")
    canon_bank = banks.canonical_manifest_bank(f"ExoRole:{raw}")
    stance = canon_bank.split(":", 1)[1]
    if stance != raw:
        raise ValueError(f"Non-canonical ExoRoleStance {raw!r} (expected {stance!r})")
    return stance


def _parse_and_reemit_effort_milli(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Expected integer MilliScalar effort, got {raw!r}")
    f_cap = capture_runner.parse_tml_effort(raw)
    f_turn = step_batcher.parse_tml_effort(raw)
    if f_cap != f_turn:
        raise ValueError(f"Effort parser disagreement on {raw!r}: {f_cap} vs {f_turn}")
    milli = int(round(f_cap * 1000.0))
    if not (0 <= milli < 1000) or milli != raw:
        raise ValueError(f"MilliScalar roundtrip mismatch {raw} -> {milli}")
    return milli


def _validate_patchable_tid(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Expected integer token ID, got {raw!r}")
    if not (0 <= raw < sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE):
        raise ValueError(f"Token ID {raw} out of 0..{sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE}")
    if raw == sidecar_banks.TOK_IMAGE_PLACEHOLDER:
        raise ValueError(f"Token ID {raw} is reserved TOK_IMAGE_PLACEHOLDER")
    patch = sidecar_banks.VocabChannelPatch(
        label="probe",
        token_id=int(raw),
        token_str="<|probe|>",
        donor_token_id=None,
        embed_row=None,
        unembed_row=None,
    )
    return int(patch.token_id)


def _validate_plain_bpe_tokens(tokens: list[int]) -> list[int]:
    out: list[int] = []
    for idx, tok in enumerate(tokens):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"Invalid plain token at {idx}: {tok!r}")
        if not (0 <= tok < grammar.INKLING_NATURAL_VOCAB_LIMIT):
            raise ValueError(
                f"Plain BPE token at {idx} ({tok}) >= {grammar.INKLING_NATURAL_VOCAB_LIMIT}"
            )
        out.append(int(tok))
    return out


def _validate_framed_wire_tokens(tokens: list[int]) -> list[int]:
    if not tokens:
        raise ValueError("FramedWireTokens must not be empty")
    cursor = "boundary"
    exo_tids = frozenset(engine.EXO_CHANNEL_TOKEN_IDS.values())
    out: list[int] = []
    for idx, tok in enumerate(tokens):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"Non-integer token {tok!r} at {idx}")
        if tok == engine.TOK_IMAGE_PLACEHOLDER or not (0 <= tok < sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE):
            raise ValueError(f"Forbidden or out-of-vocab token {tok} at {idx}")
        out.append(int(tok))
        if tok < grammar.INKLING_NATURAL_VOCAB_LIMIT:
            if cursor == "boundary":
                raise ValueError(f"Unframed plain token {tok} at {idx}")
            continue
        if tok in _ROLE_TID_TO_STR:
            if cursor != "boundary":
                raise ValueError(f"Nested role opener {tok} at {idx}")
            cursor = "sys_hdr" if tok == engine.TOK_MESSAGE_SYSTEM else "role_opened"
            continue
        if tok in exo_tids or tok == engine.TOK_INVOKE_TOOL_JSON:
            if cursor not in ("role_opened", "boundary"):
                raise ValueError(f"Unexpected tool-invoke opener {tok} at {idx}")
            cursor = "inside"
            continue
        if tok == engine.TOK_CONTENT_XML:
            if cursor not in ("sys_hdr", "role_opened"):
                raise ValueError(f"Unexpected <|content_xml|> at {idx}")
            cursor = "inside"
        elif tok in (
            engine.TOK_CONTENT_TEXT,
            engine.TOK_CONTENT_IMAGE,
            engine.TOK_CONTENT_THINKING,
            engine.TOK_CONTENT_TOOL_ERROR,
        ):
            legal = cursor == "role_opened" or (
                cursor in ("boundary", "sys_hdr") and tok == engine.TOK_CONTENT_TEXT
            )
            if not legal:
                raise ValueError(f"Unexpected content opener {tok} at {idx}")
            cursor = "inside"
        elif tok == engine.TOK_END_MESSAGE:
            if cursor != "inside":
                raise ValueError(f"Unmatched <|end_message|> at {idx}")
            cursor = "boundary"
        elif tok == engine.TOK_MODEL_END_SAMPLING:
            if cursor != "boundary" or idx == 0:
                raise ValueError(f"Misplaced <|content_model_end_sampling|> at {idx}")
        else:
            raise ValueError(f"Reserved/unused control token {tok} at {idx}")
    if cursor != "boundary":
        raise ValueError("Unclosed tml_v0 frame missing trailing <|end_message|>")
    return out


class StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExplicitTokenIdsDomainModel(StrictBase):
    token_ids: list[StrictInt]

    @field_validator("token_ids")
    @classmethod
    def _check_non_empty(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("RouteScoreDomain.token_ids must be non-empty")
        for t in v:
            if not (0 <= t <= 0xFFFF_FFFF):
                raise ValueError(f"u32 overflow {t}")
        return [int(x) for x in v]


def _parse_and_reemit_route_score_domain(raw: Any) -> Any:
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("exo_13", "exo_isa_13", "exo_channels"):
            if low == "exo_13":
                mode, _ = capture_runner._resolve_route_score_domain(
                    raw, sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE
                )
                assert mode == "exo_13"
            return "exo_13"
        if low in ("exo_13_and_text", "model_open"):
            mode, _ = capture_runner._resolve_route_score_domain(
                "exo_13_and_text", sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE
            )
            assert mode == "exo_13_and_text"
            return "exo_13_and_text"
        if low in ("ordinary_vocab", "natural_vocab"):
            mode, _ = capture_runner._resolve_route_score_domain(
                "ordinary_vocab", sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE
            )
            assert mode == "ordinary_vocab"
            return "ordinary_vocab"
        if low == "full_vocab":
            mode, _ = capture_runner._resolve_route_score_domain(
                "full_vocab", sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE
            )
            assert mode == "full_vocab"
            return "full_vocab"
        if low == "post_sigmoid_128":
            return "post_sigmoid_128"
        raise ValueError(f"Invalid RouteScoreDomain string {raw!r}")
    if isinstance(raw, dict):
        parsed = ExplicitTokenIdsDomainModel.model_validate(raw)
        valid_inkling = [
            t
            for t in parsed.token_ids
            if 0 <= t < sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE
            and t != sidecar_banks.TOK_IMAGE_PLACEHOLDER
        ]
        if len(set(valid_inkling)) >= 2:
            mode, resolved = capture_runner._resolve_route_score_domain(
                {"token_ids": parsed.token_ids},
                sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE,
            )
            if mode != "token_ids" or resolved != sorted(set(valid_inkling)):
                raise ValueError("capture_runner._resolve_route_score_domain mismatch")
        return {"token_ids": list(parsed.token_ids)}
    raise ValueError(f"Unsupported RouteScoreDomain wire value {raw!r}")


class DomainPrimitivesEnvelopeModel(StrictBase):
    coord: StrictStr
    bank: StrictStr
    non_base_bank: StrictStr
    wire_bank_key: StrictStr
    channel: StrictStr
    role_envelope: StrictStr
    role_stance: StrictStr
    splice_regime: StrictStr
    arm: StrictStr
    anchor_kind: StrictStr
    effort: StrictInt
    patchable_tid: StrictInt
    plain_tokens: list[StrictInt]
    framed_tokens: list[StrictInt]
    route_domain: Any

    def validate_and_reconstruct(self) -> dict[str, Any]:
        coord_out = _parse_and_reemit_site(self.coord, enforce_topology=True)
        bank_out = _parse_and_reemit_bank(self.bank, forbid_base=False)
        non_base_out = _parse_and_reemit_bank(self.non_base_bank, forbid_base=True)
        wbk_out = _parse_and_reemit_bank(self.wire_bank_key, forbid_base=False)
        ch_out = _parse_and_reemit_channel(self.channel)

        if self.role_envelope not in _ROLE_STR_TO_TAG:
            raise ValueError(f"Invalid ExoRoleEnvelope {self.role_envelope!r}")
        role_tid = _ROLE_OPENERS_MAP[_ROLE_STR_TO_TAG[self.role_envelope]]
        role_env_out = _ROLE_TID_TO_STR[role_tid]

        stance_out = _parse_and_reemit_role_stance(self.role_stance)
        regime_enum = banks.SpliceRegime(self.splice_regime)

        norm_arm = bundle_io.normalize_arm_name(self.arm)
        norm_kind = bundle_io.normalize_anchor_kind(self.anchor_kind)
        if norm_kind in bundle_io.VALID_ANCHOR_KINDS:
            _ = banks.AnchorKind(norm_kind)
        rec = bundle_io.AnchorRecord(
            anchor_id=0,
            parent_anchor_id=None,
            run_id="proptest_run",
            task_id="proptest_task",
            arm=norm_arm,
            habitat="swe",
            role_stance=stance_out,
            anchor_kind=norm_kind,
            channel=ch_out,
        )
        coerced = bundle_io._coerce_anchor_dict(rec)

        effort_out = _parse_and_reemit_effort_milli(self.effort)
        patch_tid_out = _validate_patchable_tid(self.patchable_tid)
        plain_out = _validate_plain_bpe_tokens(self.plain_tokens)
        framed_out = _validate_framed_wire_tokens(self.framed_tokens)
        route_out = _parse_and_reemit_route_score_domain(self.route_domain)

        return {
            "coord": coord_out,
            "bank": bank_out,
            "non_base_bank": non_base_out,
            "wire_bank_key": wbk_out,
            "channel": str(coerced["channel"]),
            "role_envelope": role_env_out,
            "role_stance": str(coerced["role_stance"]),
            "splice_regime": regime_enum.value,
            "arm": str(coerced["arm"]),
            "anchor_kind": str(coerced["anchor_kind"]),
            "effort": effort_out,
            "patchable_tid": patch_tid_out,
            "plain_tokens": plain_out,
            "framed_tokens": framed_out,
            "route_domain": route_out,
        }


PenOwnerLiteral = Literal["HarnessPen", "RouterPen", "PayloadPen"]
RelayPhaseLiteral = Literal[
    "ThinkingBody",
    "PostThinkingPrefill",
    "TurnOpenPrefill",
    "ModeLabel",
    "PostModePrefill",
    "PlanBody",
    "PostPlanPrefill",
    "PayloadBody",
    "TurnComplete",
]


class GrammarUnconstrainedModel(StrictBase):
    kind: Literal["unconstrained"]

    def to_wire(self) -> dict[str, Any]:
        raw = {"kind": "unconstrained"}
        if not grammar._is_unconstrained_grammar_spec(raw):
            raise ValueError("Expected unconstrained grammar spec")
        return {"kind": "unconstrained"}


class GrammarLarkModel(StrictBase):
    kind: Literal["lark_grammar"]
    spec: StrictStr

    def to_wire(self) -> dict[str, Any]:
        lark_out = grammar._grammar_to_lark({"kind": "lark_grammar", "spec": self.spec}, _MOCK_TOK)
        if lark_out != self.spec:
            raise ValueError("LarkGrammar roundtrip mismatch")
        return {"kind": "lark_grammar", "spec": str(lark_out)}


class GrammarJsonSchemaModel(StrictBase):
    kind: Literal["json_schema"]
    spec: Any

    def to_wire(self) -> dict[str, Any]:
        compiled = grammar._grammar_to_lark({"kind": "json_schema", "spec": self.spec}, _MOCK_TOK)
        if not isinstance(compiled, str) or not compiled:
            raise ValueError("JsonSchema failed to compile via llguidance")
        return {"kind": "json_schema", "spec": self.spec}


class GrammarLiteralSetModel(StrictBase):
    kind: Literal["literal_set"]
    spec: list[StrictStr]

    @field_validator("spec")
    @classmethod
    def _non_empty_literals(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("GrammarCartridgeSpec::LiteralSet requires >= 1 literal")
        return list(v)

    def to_wire(self) -> dict[str, Any]:
        compiled = grammar._grammar_to_lark({"kind": "literal_set", "spec": self.spec}, _MOCK_TOK)
        if not isinstance(compiled, str) or not compiled.startswith("start:"):
            raise ValueError(f"LiteralSet failed _grammar_to_lark: {compiled!r}")
        return {"kind": "literal_set", "spec": [str(s) for s in self.spec]}


GrammarSpecUnion = Annotated[
    Union[
        GrammarUnconstrainedModel,
        GrammarLarkModel,
        GrammarJsonSchemaModel,
        GrammarLiteralSetModel,
    ],
    Field(discriminator="kind"),
]


class Visit41DeflationWireSpecModel(StrictBase):
    gamma: JsonNum
    prior_whitened_vectors: list[list[JsonNum]] = Field(default_factory=list)
    rut_cosine_threshold: JsonNum | None = None
    spec_sha16: StrictStr | None = None
    safetensors_path: StrictStr | None = None
    safetensors_blob_sha256: StrictStr | None = None
    max_rut_lag: StrictInt = 4

    @model_validator(mode="after")
    def _validate_bounds(self) -> "Visit41DeflationWireSpecModel":
        g = float(self.gamma)
        if not math.isfinite(g) or g < 0.0:
            raise ValueError(f"Invalid gamma {self.gamma!r}")
        if self.max_rut_lag < 1:
            raise ValueError("max_rut_lag must be >= 1")
        if self.rut_cosine_threshold is not None and not math.isfinite(float(self.rut_cosine_threshold)):
            raise ValueError("Non-finite rut_cosine_threshold")
        for row in self.prior_whitened_vectors:
            if any(not math.isfinite(float(x)) for x in row):
                raise ValueError("Non-finite prior_whitened_vectors entry")
        if self.safetensors_blob_sha256 is not None:
            self.safetensors_blob_sha256 = blob_store.validate_sha256_hex(self.safetensors_blob_sha256)
        return self

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gamma": float(self.gamma),
            "max_rut_lag": int(self.max_rut_lag),
        }
        if self.prior_whitened_vectors:
            out["prior_whitened_vectors"] = [[float(x) for x in r] for r in self.prior_whitened_vectors]
        if self.rut_cosine_threshold is not None:
            out["rut_cosine_threshold"] = float(self.rut_cosine_threshold)
        if self.spec_sha16 is not None:
            out["spec_sha16"] = str(self.spec_sha16)
        if self.safetensors_path is not None:
            out["safetensors_path"] = str(self.safetensors_path)
        if self.safetensors_blob_sha256 is not None:
            out["safetensors_blob_sha256"] = str(self.safetensors_blob_sha256)
        return out


class ExoPlanGearShiftSpecModel(StrictBase):
    plan_bank: StrictStr
    section_header_markdown: StrictStr
    max_plan_tokens: StrictInt
    arm_visit41_deflator: StrictBool

    def to_wire(self) -> dict[str, Any]:
        if self.max_plan_tokens < 0:
            raise ValueError("max_plan_tokens must be >= 0")
        return {
            "plan_bank": _parse_and_reemit_bank(self.plan_bank),
            "section_header_markdown": str(self.section_header_markdown),
            "max_plan_tokens": int(self.max_plan_tokens),
            "arm_visit41_deflator": bool(self.arm_visit41_deflator),
        }


class ExoIsaBranchSpecModel(StrictBase):
    channel: StrictStr
    plan_gear_shift: ExoPlanGearShiftSpecModel | None = None
    payload_bank: StrictStr
    payload_grammar: GrammarSpecUnion
    max_payload_tokens: StrictInt
    prefill_hud_text: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        if self.max_payload_tokens < 0:
            raise ValueError("max_payload_tokens must be >= 0")
        ch = _parse_and_reemit_channel(self.channel)
        out: dict[str, Any] = {
            "channel": ch,
            "payload_bank": _parse_and_reemit_bank(self.payload_bank),
            "payload_grammar": self.payload_grammar.to_wire(),
            "max_payload_tokens": int(self.max_payload_tokens),
        }
        if self.plan_gear_shift is not None:
            out["plan_gear_shift"] = self.plan_gear_shift.to_wire()
        if self.prefill_hud_text is not None:
            out["prefill_hud_text"] = str(self.prefill_hud_text)
        return out


class ExoSamplingParamsModel(StrictBase):
    temperature: JsonNum
    min_p: JsonNum
    seed: StrictInt | None = None

    def to_wire(self) -> dict[str, Any]:
        temp = float(self.temperature)
        mp = float(self.min_p)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"Invalid temperature {temp}")
        if not math.isfinite(mp) or not (0.0 <= mp <= 1.0):
            raise ValueError(f"Invalid min_p {mp}")
        out: dict[str, Any] = {"temperature": temp, "min_p": mp}
        if self.seed is not None:
            if not (0 <= self.seed <= 0xFFFF_FFFF_FFFF_FFFF):
                raise ValueError("seed out of u64")
            out["seed"] = int(self.seed)
        return out


class ExoSeededThinkWireSpecModel(StrictBase):
    mode: Literal["seeded_think"]
    stem_markdown: StrictStr
    stem_token_ids: list[StrictInt] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        if not self.stem_markdown or "\x00" in self.stem_markdown or "\r" in self.stem_markdown:
            raise ValueError("Invalid stem_markdown")
        for t in self.stem_token_ids:
            if not (0 <= t < banks.INKLING_NATURAL_VOCAB_LIMIT):
                raise ValueError(f"Invalid stem token {t}")
        out: dict[str, Any] = {
            "mode": "seeded_think",
            "stem_markdown": str(self.stem_markdown),
        }
        if self.stem_token_ids:
            out["stem_token_ids"] = [int(t) for t in self.stem_token_ids]
        return out


class ExoGuidedReplayWireSpecModel(StrictBase):
    mode: Literal["guided_replay"]
    orient_thinking_md: StrictStr = ""
    orient_token_ids: list[StrictInt] = Field(default_factory=list)
    plan_body_md: StrictStr | None = None
    plan_body_token_ids: list[StrictInt] = Field(default_factory=list)
    channel: StrictStr
    raw_payload: StrictStr
    payload_token_ids: list[StrictInt] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        if "\x00" in self.orient_thinking_md or "\x00" in self.raw_payload:
            raise ValueError("NUL in guided_replay")
        if self.plan_body_md is not None and "\x00" in self.plan_body_md:
            raise ValueError("NUL in plan_body_md")
        if self.plan_body_md is None and self.plan_body_token_ids:
            raise ValueError("plan_body_token_ids without plan_body_md")
        for seq in (self.orient_token_ids, self.plan_body_token_ids, self.payload_token_ids):
            for t in seq:
                if not (0 <= t < banks.INKLING_NATURAL_VOCAB_LIMIT):
                    raise ValueError(f"Invalid guided token {t}")
        out: dict[str, Any] = {
            "mode": "guided_replay",
            "orient_thinking_md": str(self.orient_thinking_md),
            "channel": _parse_and_reemit_channel(self.channel),
            "raw_payload": str(self.raw_payload),
        }
        if self.orient_token_ids:
            out["orient_token_ids"] = [int(t) for t in self.orient_token_ids]
        if self.plan_body_md is not None:
            out["plan_body_md"] = str(self.plan_body_md)
        if self.plan_body_token_ids:
            out["plan_body_token_ids"] = [int(t) for t in self.plan_body_token_ids]
        if self.payload_token_ids:
            out["payload_token_ids"] = [int(t) for t in self.payload_token_ids]
        return out


ExoTurnActuationWireUnion = Annotated[
    Union[ExoSeededThinkWireSpecModel, ExoGuidedReplayWireSpecModel],
    Field(discriminator="mode"),
]


class ExoIsaTurnRequestSpecModel(StrictBase):
    role_stance_bank: StrictStr
    orient_bank: StrictStr = "OrientTrunk"
    effort: StrictInt
    wire_profile: Literal["LegacyJson", "NativeSympathetic", "TmlNativeBash"] = "LegacyJson"
    thinking_budget_policy: Literal["abort_on_budget", "force_close_at_budget"] = "abort_on_budget"
    max_orient_thinking_tokens: StrictInt = 16384
    branches: list[ExoIsaBranchSpecModel]
    visit41_deflator: Visit41DeflationWireSpecModel | None = None
    sampling: ExoSamplingParamsModel = Field(
        default_factory=lambda: ExoSamplingParamsModel(temperature=1.0, min_p=0.02)
    )
    kv_slot: StrictStr | None = None
    save_pre_turn_snapshot: StrictStr | None = None
    save_post_turn_snapshot: StrictStr | None = None
    capture_sites: list[StrictStr] = Field(default_factory=list)
    capture_residual: StrictBool = False
    clause_token_spans: list[tuple[StrictInt, StrictInt]] = Field(default_factory=list)
    capture_anchor_kinds: list[StrictStr] = Field(default_factory=list)
    states_safetensors_out: StrictStr | None = None
    emit_states_blob: StrictBool = False
    turn_actuation: ExoTurnActuationWireUnion | None = None

    def to_wire(self) -> dict[str, Any]:
        parsed_spans = step_batcher.parse_clause_token_spans(self.clause_token_spans)
        parsed_kinds = [step_batcher.normalize_anchor_kind(k) for k in self.capture_anchor_kinds]
        seen_ch: set[str] = set()
        branches_wire = []
        for b in self.branches:
            bw = b.to_wire()
            if bw["channel"] in seen_ch:
                raise ValueError(f"Duplicate branch channel {bw['channel']!r}")
            seen_ch.add(bw["channel"])
            branches_wire.append(bw)
        out: dict[str, Any] = {
            "role_stance_bank": _parse_and_reemit_bank(self.role_stance_bank),
            "orient_bank": _parse_and_reemit_bank(self.orient_bank),
            "effort": _parse_and_reemit_effort_milli(self.effort),
            "max_orient_thinking_tokens": int(self.max_orient_thinking_tokens),
            "branches": branches_wire,
            "wire_profile": self.wire_profile,
            "thinking_budget_policy": self.thinking_budget_policy,
            "sampling": self.sampling.to_wire(),
            "capture_residual": bool(self.capture_residual),
        }
        if self.visit41_deflator is not None:
            out["visit41_deflator"] = self.visit41_deflator.to_wire()
        if self.kv_slot is not None:
            out["kv_slot"] = str(self.kv_slot)
        if self.save_pre_turn_snapshot is not None:
            out["save_pre_turn_snapshot"] = str(self.save_pre_turn_snapshot)
        if self.save_post_turn_snapshot is not None:
            out["save_post_turn_snapshot"] = str(self.save_post_turn_snapshot)
        if self.capture_sites:
            out["capture_sites"] = [
                _parse_and_reemit_site(s, enforce_topology=True) for s in self.capture_sites
            ]
        if parsed_spans:
            out["clause_token_spans"] = [[int(lo), int(hi)] for lo, hi in parsed_spans]
        if parsed_kinds:
            out["capture_anchor_kinds"] = parsed_kinds
        if self.states_safetensors_out is not None:
            out["states_safetensors_out"] = str(self.states_safetensors_out)
        if self.emit_states_blob:
            out["emit_states_blob"] = True
        if self.turn_actuation is not None:
            out["turn_actuation"] = self.turn_actuation.to_wire()
        return out


class ReplaySuffixSpanModel(StrictBase):
    bank: StrictStr
    pen: PenOwnerLiteral
    token_ids: list[StrictInt]

    def to_wire(self) -> dict[str, Any]:
        for t in self.token_ids:
            if not (0 <= t <= 0xFFFF_FFFF):
                raise ValueError(f"Invalid token_id {t}")
        return {
            "bank": _parse_and_reemit_bank(self.bank),
            "pen": str(self.pen),
            "token_ids": [int(t) for t in self.token_ids],
        }


class Collar4SpliceWireSpecModel(StrictBase):
    regime: StrictStr
    prefix_unchanged_tokens: StrictInt
    old_suffix_start_token: StrictInt
    new_suffix_start_token: StrictInt
    collar_tokens: StrictInt

    def to_wire(self) -> dict[str, Any]:
        reg = banks.SpliceRegime(self.regime)
        if any(
            x < 0
            for x in (
                self.prefix_unchanged_tokens,
                self.old_suffix_start_token,
                self.new_suffix_start_token,
                self.collar_tokens,
            )
        ):
            raise ValueError("Negative splice coordinate")
        return {
            "regime": reg.value,
            "prefix_unchanged_tokens": int(self.prefix_unchanged_tokens),
            "old_suffix_start_token": int(self.old_suffix_start_token),
            "new_suffix_start_token": int(self.new_suffix_start_token),
            "collar_tokens": int(self.collar_tokens),
        }


class ReqRuntimeMetadata(StrictBase):
    op: Literal["runtime_metadata"]
    include_installed_substrate: StrictBool = False

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(exclude_defaults=True)


class ReqEffectiveTokenizerChunk(StrictBase):
    op: Literal["effective_tokenizer_chunk"]
    offset: StrictInt = Field(ge=0)

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump()


class ReqResetSession(StrictBase):
    op: Literal["reset_session"]
    kv_slot: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": "reset_session"}
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        return out


class ReqBeginTask(StrictBase):
    op: Literal["begin_task", "reset_task_state"]
    kv_slot: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": "begin_task"}
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        return out


class ReqPrefill(StrictBase):
    op: Literal["prefill"]
    kv_slot: StrictStr | None = None
    bank: StrictStr
    pen: PenOwnerLiteral
    text: StrictStr
    token_batches: list[list[StrictInt]] = Field(default_factory=list)
    reset_kv: StrictBool = False
    capture_layers: list[StrictInt] = Field(default_factory=list)
    capture_sites: list[StrictStr] = Field(default_factory=list)
    capture_residual: StrictBool = False

    def to_wire(self) -> dict[str, Any]:
        for lyr in self.capture_layers:
            if not banks._is_canonical_layer_key(str(lyr)):
                raise ValueError(f"Invalid capture_layers entry {lyr!r}")
        out: dict[str, Any] = {
            "op": "prefill",
            "bank": _parse_and_reemit_bank(self.bank),
            "pen": str(self.pen),
            "text": str(self.text),
            "reset_kv": bool(self.reset_kv),
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.token_batches:
            out["token_batches"] = [[int(t) for t in batch] for batch in self.token_batches]
        if self.capture_layers:
            out["capture_layers"] = [int(l) for l in self.capture_layers]
        if self.capture_sites:
            out["capture_sites"] = [
                _parse_and_reemit_site(s, enforce_topology=True) for s in self.capture_sites
            ]
        if self.capture_residual:
            out["capture_residual"] = True
        return out


class ThinkingSampler(StrictBase):
    temperature: StrictFloat = Field(ge=0, allow_inf_nan=False)
    top_p: StrictFloat = Field(gt=0, le=1)
    min_p: StrictFloat = Field(ge=0, le=1)
    seed: StrictInt | None = Field(default=None, ge=0, le=2**64 - 1)

class ReqSampleToken(StrictBase):
    thinking_sampling: ThinkingSampler | None = None
    op: Literal["sample_token"]
    kv_slot: StrictStr | None = None
    bank: StrictStr
    pen: PenOwnerLiteral
    phase: RelayPhaseLiteral
    allowed_token_ids: list[StrictInt] | None = None
    grammar_spec: GrammarSpecUnion | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "sample_token",
            "bank": _parse_and_reemit_bank(self.bank),
            "pen": str(self.pen),
            "phase": str(self.phase),
        }
        if self.thinking_sampling is not None:
            out["thinking_sampling"] = self.thinking_sampling.model_dump(exclude_none=True)
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.allowed_token_ids is not None:
            out["allowed_token_ids"] = [int(t) for t in self.allowed_token_ids]
        if self.grammar_spec is not None:
            out["grammar_spec"] = self.grammar_spec.to_wire()
        return out


class ReqConsumeToken(StrictBase):
    op: Literal["consume_token"]
    kv_slot: StrictStr | None = None
    bank: StrictStr
    pen: PenOwnerLiteral
    token_id: StrictInt
    capture_layers: list[StrictInt] = Field(default_factory=list)
    capture_sites: list[StrictStr] = Field(default_factory=list)
    capture_residual: StrictBool = False

    def to_wire(self) -> dict[str, Any]:
        if not (0 <= self.token_id <= 0xFFFF_FFFF):
            raise ValueError(f"Invalid token_id {self.token_id}")
        for lyr in self.capture_layers:
            if not banks._is_canonical_layer_key(str(lyr)):
                raise ValueError(f"Invalid capture_layers entry {lyr!r}")
        out: dict[str, Any] = {
            "op": "consume_token",
            "bank": _parse_and_reemit_bank(self.bank),
            "pen": str(self.pen),
            "token_id": int(self.token_id),
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.capture_layers:
            out["capture_layers"] = [int(l) for l in self.capture_layers]
        if self.capture_sites:
            out["capture_sites"] = [
                _parse_and_reemit_site(s, enforce_topology=True) for s in self.capture_sites
            ]
        if self.capture_residual:
            out["capture_residual"] = True
        return out


class ReqGenerateSpan(ExoIsaTurnRequestSpecModel):
    op: Literal["generate_span"]

    def to_wire(self) -> dict[str, Any]:
        base = super().to_wire()
        return {"op": "generate_span", **base}


class ReqGenerateSpanBatch(StrictBase):
    op: Literal["generate_span_batch"]
    kv_slot: StrictStr | None = None
    specs: list[ExoIsaTurnRequestSpecModel]

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "generate_span_batch",
            "specs": [s.to_wire() for s in self.specs],
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        return out


class WhitenerArtifactRefModel(StrictBase):
    safetensors_path: StrictStr | None = None
    sha256: StrictStr
    blob_sha256: StrictStr | None = None
    canonical_model_family: StrictStr | None = None
    fit_split_id: StrictStr | None = None
    rank_cutoff_tau: JsonNum | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"sha256": blob_store.validate_sha256_hex(self.sha256)}
        if self.safetensors_path is not None:
            out["safetensors_path"] = str(self.safetensors_path)
        if self.blob_sha256 is not None:
            out["blob_sha256"] = blob_store.validate_sha256_hex(self.blob_sha256)
        if self.canonical_model_family is not None:
            out["canonical_model_family"] = str(self.canonical_model_family)
        if self.fit_split_id is not None:
            out["fit_split_id"] = str(self.fit_split_id)
        if self.rank_cutoff_tau is not None:
            out["rank_cutoff_tau"] = float(self.rank_cutoff_tau)
        return out


class QwenInterventionSiteSpecModel(StrictBase):
    layer: StrictInt
    stem_lo: StrictInt
    stem_hi: StrictInt
    hook_point: Literal["pre_mlp_normalized", "resid_pre", "resid_post", "post_mlp_residual"] = "pre_mlp_normalized"

    def to_wire(self) -> dict[str, Any]:
        return {
            "layer": int(self.layer),
            "stem_lo": int(self.stem_lo),
            "stem_hi": int(self.stem_hi),
            "hook_point": str(self.hook_point),
        }


class QwenPrefixSpanSpecModel(StrictBase):
    bank: StrictStr
    token_ids: list[StrictInt]

    def to_wire(self) -> dict[str, Any]:
        if not self.token_ids:
            raise ValueError("QwenPrefixSpanSpec.token_ids must not be empty")
        return {
            "bank": _parse_and_reemit_bank(self.bank),
            "token_ids": [int(t) for t in self.token_ids],
        }


class QwenPinDisabledModel(StrictBase):
    mode: Literal["disabled"]

    def to_wire(self) -> dict[str, Any]:
        return {"mode": "disabled"}


class QwenPinSqlUserPromptModel(StrictBase):
    mode: Literal["sql_user_prompt"]
    max_rank: StrictInt | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": "sql_user_prompt"}
        if self.max_rank is not None:
            if self.max_rank < 1:
                raise ValueError("max_rank must be >= 1")
            out["max_rank"] = int(self.max_rank)
        return out


class QwenPinExplicitIndicesModel(StrictBase):
    mode: Literal["explicit_indices"]
    token_indices: list[StrictInt]
    max_rank: StrictInt | None = None

    def to_wire(self) -> dict[str, Any]:
        if not self.token_indices:
            raise ValueError("token_indices must not be empty")
        out: dict[str, Any] = {
            "mode": "explicit_indices",
            "token_indices": [int(i) for i in self.token_indices],
        }
        if self.max_rank is not None:
            if self.max_rank < 1:
                raise ValueError("max_rank must be >= 1")
            out["max_rank"] = int(self.max_rank)
        return out


QwenPinSubspaceUnion = Annotated[
    Union[QwenPinDisabledModel, QwenPinSqlUserPromptModel, QwenPinExplicitIndicesModel],
    Field(discriminator="mode"),
]


class QwenSiblingTurnSpecModel(StrictBase):
    prompt_token_ids: list[StrictInt]
    prefix_kv_slot: StrictStr | None = None
    prefix_spans: list[QwenPrefixSpanSpecModel] = Field(default_factory=list)
    persist_lane_kv_slots: list[StrictStr | None] = Field(default_factory=list)
    phase: RelayPhaseLiteral | None = None
    grammar_spec: GrammarSpecUnion | None = None
    pin_subspace: QwenPinSubspaceUnion | None = None
    max_new_tokens: StrictInt
    temperature: JsonNum = 0.0
    top_p: JsonNum = 1.0
    min_p: JsonNum = 0.0
    seed: StrictInt = 0
    stop_token_ids: list[StrictInt] = Field(default_factory=list)
    bank: StrictStr = "Base"
    kv_slot: StrictStr | None = None
    capture_layers: list[StrictInt] = Field(default_factory=list)
    capture_residual: StrictBool = False
    record_post_eos_final_forward: StrictBool = False
    sidecar_safetensors_out: StrictStr | None = None
    emit_sidecar_blob: StrictBool = False

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "prompt_token_ids": [int(t) for t in self.prompt_token_ids],
            "max_new_tokens": int(self.max_new_tokens),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "min_p": float(self.min_p),
            "seed": int(self.seed),
            "stop_token_ids": [int(t) for t in self.stop_token_ids],
            "bank": _parse_and_reemit_bank(self.bank),
        }
        if self.prefix_kv_slot is not None:
            out["prefix_kv_slot"] = banks._normalize_kv_slot_id(self.prefix_kv_slot)
        if self.prefix_spans:
            out["prefix_spans"] = [sp.to_wire() for sp in self.prefix_spans]
        if self.persist_lane_kv_slots:
            out["persist_lane_kv_slots"] = [
                (banks._normalize_kv_slot_id(s) if s is not None else None)
                for s in self.persist_lane_kv_slots
            ]
        if self.phase is not None:
            out["phase"] = str(self.phase)
        if self.grammar_spec is not None:
            out["grammar_spec"] = self.grammar_spec.to_wire()
        if self.pin_subspace is not None:
            out["pin_subspace"] = self.pin_subspace.to_wire()
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.capture_layers:
            out["capture_layers"] = [int(x) for x in self.capture_layers]
        if self.capture_residual:
            out["capture_residual"] = True
        if self.record_post_eos_final_forward:
            out["record_post_eos_final_forward"] = True
        if self.sidecar_safetensors_out is not None:
            out["sidecar_safetensors_out"] = str(self.sidecar_safetensors_out)
        if self.emit_sidecar_blob:
            out["emit_sidecar_blob"] = True
        return out


class ReqGenerateDeflatedSiblings(StrictBase):
    op: Literal["generate_deflated_siblings"]
    kv_slot: StrictStr | None = None
    base_turn: ExoIsaTurnRequestSpecModel | None = None
    qwen_turn: QwenSiblingTurnSpecModel | None = None
    k_siblings: StrictInt
    stem_tokens: StrictInt = 32
    include_unperturbed_reference: StrictBool = False
    arm: Literal["deflated", "random", "sham_deflate"] = "deflated"
    gamma: JsonNum = 1.0
    intervention_site: QwenInterventionSiteSpecModel | None = None
    whitener_spec: Visit41DeflationWireSpecModel | None = None
    whitener_ref: WhitenerArtifactRefModel | None = None
    basis_safetensors_out: StrictStr | None = None
    emit_basis_blob: StrictBool = False
    seed_base: StrictInt | None = None
    target_kv_slots: list[StrictStr] = Field(default_factory=list)
    baseline_turn_spans: list[ReplaySuffixSpanModel] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        if not (1 <= self.k_siblings <= step_batcher.MAX_DEFLATED_SIBLINGS):
            raise ValueError(f"k_siblings {self.k_siblings} out of range")
        if (self.base_turn is None) == (self.qwen_turn is None):
            raise ValueError("generate_deflated_siblings requires exactly one of base_turn or qwen_turn")
        g = float(self.gamma)
        if self.qwen_turn is not None:
            if self.intervention_site is None:
                raise ValueError("qwen_turn requires intervention_site")
            if not math.isfinite(g) or g < 0.0 or (self.arm != "random" and g == 0.0):
                raise ValueError(f"invalid qwen gamma {g} for arm {self.arm}")
            out: dict[str, Any] = {
                "op": "generate_deflated_siblings",
                "qwen_turn": self.qwen_turn.to_wire(),
                "k_siblings": int(self.k_siblings),
                "arm": str(self.arm),
                "gamma": g,
                "intervention_site": self.intervention_site.to_wire(),
            }
            if self.kv_slot is not None:
                out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
            if self.include_unperturbed_reference:
                out["include_unperturbed_reference"] = True
            if self.whitener_ref is not None:
                out["whitener_ref"] = self.whitener_ref.to_wire()
            if self.basis_safetensors_out is not None:
                out["basis_safetensors_out"] = str(self.basis_safetensors_out)
            if self.emit_basis_blob:
                out["emit_basis_blob"] = True
            return out
        assert self.base_turn is not None
        if not (1 <= self.stem_tokens <= step_batcher.MAX_DEFLATED_SIBLING_STEM_TOKENS):
            raise ValueError(f"stem_tokens {self.stem_tokens} out of range")
        allows_zero = self.arm in ("random", "sham_deflate")
        if not math.isfinite(g) or (allows_zero and g < 0.0) or ((not allows_zero) and g <= 0.0):
            raise ValueError(f"gamma {g} invalid for arm {self.arm}")
        out = {
            "op": "generate_deflated_siblings",
            "base_turn": self.base_turn.to_wire(),
            "k_siblings": int(self.k_siblings),
            "stem_tokens": int(self.stem_tokens),
            "gamma": g,
        }
        if self.arm != "deflated":
            out["arm"] = str(self.arm)
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.whitener_spec is not None:
            out["whitener_spec"] = self.whitener_spec.to_wire()
        if self.basis_safetensors_out is not None:
            out["basis_safetensors_out"] = str(self.basis_safetensors_out)
        if self.emit_basis_blob:
            out["emit_basis_blob"] = True
        if self.seed_base is not None:
            out["seed_base"] = int(self.seed_base)
        if self.target_kv_slots:
            out["target_kv_slots"] = [banks._normalize_kv_slot_id(s) for s in self.target_kv_slots]
        if self.baseline_turn_spans:
            out["baseline_turn_spans"] = [sp.to_wire() for sp in self.baseline_turn_spans]
        return out


class ReqGenerateRawTokens(StrictBase):
    op: Literal["generate_raw_tokens"]
    phase: Literal["ThinkingBody"] | None = None
    kv_slot: StrictStr | None = None
    slot_id: StrictStr | None = None
    prompt_token_ids: list[StrictInt] = Field(default_factory=list)
    prefix_slot_id: StrictStr | None = None
    append_token_ids: list[StrictInt] = Field(default_factory=list)
    max_new_tokens: StrictInt
    temperature: JsonNum = 0.0
    top_p: JsonNum = 1.0
    min_p: JsonNum = 0.0
    seed: StrictInt | None = None
    stop_token_ids: list[StrictInt] = Field(default_factory=list)
    bank: StrictStr = "Base"

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "generate_raw_tokens",
            "max_new_tokens": int(self.max_new_tokens),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "min_p": float(self.min_p),
            "stop_token_ids": [int(t) for t in self.stop_token_ids],
            "bank": _parse_and_reemit_bank(self.bank),
        }
        if self.phase is not None:
            out["phase"] = self.phase
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.slot_id is not None:
            out["slot_id"] = str(self.slot_id)
        if self.prompt_token_ids:
            out["prompt_token_ids"] = [int(t) for t in self.prompt_token_ids]
        if self.prefix_slot_id is not None:
            out["prefix_slot_id"] = str(self.prefix_slot_id)
        if self.append_token_ids:
            out["append_token_ids"] = [int(t) for t in self.append_token_ids]
        if self.seed is not None:
            out["seed"] = int(self.seed)
        return out


class ReqGenerateRawTokensBatch(StrictBase):
    op: Literal["generate_raw_tokens_batch"]
    prompts_token_ids: list[list[StrictInt]] | None = None
    prompts_text: list[StrictStr] | None = None
    max_new_tokens: StrictInt
    temperature: JsonNum = 0.0
    top_p: JsonNum = 1.0
    min_p: JsonNum = 0.0
    seed: StrictInt | None = None
    stop_token_ids: list[StrictInt] = Field(default_factory=list)
    stop_text_delimiters: list[StrictStr] = Field(default_factory=list)
    bank: StrictStr = "Base"

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "generate_raw_tokens_batch",
            "max_new_tokens": int(self.max_new_tokens),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "min_p": float(self.min_p),
            "stop_token_ids": [int(t) for t in self.stop_token_ids],
            "bank": _parse_and_reemit_bank(self.bank),
        }
        if self.prompts_token_ids is not None:
            out["prompts_token_ids"] = [[int(t) for t in row] for row in self.prompts_token_ids]
        if self.prompts_text is not None:
            out["prompts_text"] = [str(s) for s in self.prompts_text]
        if self.seed is not None:
            out["seed"] = int(self.seed)
        if self.stop_text_delimiters:
            out["stop_text_delimiters"] = [str(d) for d in self.stop_text_delimiters]
        return out


class ReqInspectBf16Forward(StrictBase):
    op: Literal["inspect_bf16_forward"]
    kv_slot: StrictStr | None = None
    token_ids: list[StrictInt]
    inspect_layers: list[StrictInt]
    bank: StrictStr = "Base"
    restore_layer_inputs: dict[StrictStr, list[list[JsonNum]]] = Field(default_factory=dict)
    restore_sidecar_path: StrictStr | None = None
    record_sidecar_out: StrictStr | None = None
    return_layer_inputs_inline: StrictBool = False
    top_k_logits: StrictInt = 16

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "inspect_bf16_forward",
            "token_ids": [int(t) for t in self.token_ids],
            "inspect_layers": [int(x) for x in self.inspect_layers],
            "bank": _parse_and_reemit_bank(self.bank),
            "top_k_logits": int(self.top_k_logits),
        }
        if self.restore_layer_inputs:
            restored: dict[str, Any] = {}
            for k, mat in self.restore_layer_inputs.items():
                if not banks._is_canonical_layer_key(k):
                    raise ValueError(f"Non-canonical layer key {k!r}")
                restored[str(int(k))] = [[float(v) for v in row] for row in mat]
            out["restore_layer_inputs"] = restored
        if self.restore_sidecar_path is not None:
            out["restore_sidecar_path"] = str(self.restore_sidecar_path)
        if self.record_sidecar_out is not None:
            out["record_sidecar_out"] = str(self.record_sidecar_out)
        if self.return_layer_inputs_inline:
            out["return_layer_inputs_inline"] = True
        return out


class ReqVerifyCausalForkSwap(StrictBase):
    op: Literal["verify_causal_fork_swap"]
    layer_idx: StrictInt
    prefix_a_ids: list[StrictInt]
    prefix_b_ids: list[StrictInt]
    same_as_a_donor_ids: list[StrictInt]
    same_as_b_donor_ids: list[StrictInt]
    action_a_token_ids: list[StrictInt]
    action_b_token_ids: list[StrictInt]
    action_window_len: StrictInt = 1
    filler_window_positions_a: list[StrictInt] | None = None
    filler_window_positions_b: list[StrictInt] | None = None
    max_continuation_tokens: StrictInt = 16
    stop_token_ids: list[StrictInt] = Field(default_factory=list)
    temperature: JsonNum = 0.0
    seed: StrictInt | None = None
    alpha: JsonNum = 1.0
    bank: StrictStr = "Base"
    donor_bank: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "verify_causal_fork_swap",
            "layer_idx": int(self.layer_idx),
            "prefix_a_ids": [int(t) for t in self.prefix_a_ids],
            "prefix_b_ids": [int(t) for t in self.prefix_b_ids],
            "same_as_a_donor_ids": [int(t) for t in self.same_as_a_donor_ids],
            "same_as_b_donor_ids": [int(t) for t in self.same_as_b_donor_ids],
            "action_a_token_ids": [int(t) for t in self.action_a_token_ids],
            "action_b_token_ids": [int(t) for t in self.action_b_token_ids],
            "action_window_len": int(self.action_window_len),
            "max_continuation_tokens": int(self.max_continuation_tokens),
            "temperature": float(self.temperature),
            "alpha": float(self.alpha),
            "bank": _parse_and_reemit_bank(self.bank),
        }
        if self.filler_window_positions_a is not None:
            out["filler_window_positions_a"] = [int(i) for i in self.filler_window_positions_a]
        if self.filler_window_positions_b is not None:
            out["filler_window_positions_b"] = [int(i) for i in self.filler_window_positions_b]
        if self.stop_token_ids:
            out["stop_token_ids"] = [int(t) for t in self.stop_token_ids]
        if self.seed is not None:
            out["seed"] = int(self.seed)
        if self.donor_bank is not None:
            out["donor_bank"] = _parse_and_reemit_bank(self.donor_bank)
        return out


class ReqReplayFromSnapshot(StrictBase):
    op: Literal["replay_from_snapshot"]
    kv_slot: StrictStr | None = None
    snapshot_id: StrictStr
    prefix_unchanged_tokens: StrictInt
    expected_prefix_sha256: StrictStr | None = None
    suffix_spans: list[ReplaySuffixSpanModel]
    save_post_replay_snapshot: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        if self.prefix_unchanged_tokens < 0:
            raise ValueError("prefix_unchanged_tokens must be >= 0")
        out: dict[str, Any] = {
            "op": "replay_from_snapshot",
            "snapshot_id": str(self.snapshot_id),
            "prefix_unchanged_tokens": int(self.prefix_unchanged_tokens),
            "suffix_spans": [sp.to_wire() for sp in self.suffix_spans],
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.expected_prefix_sha256 is not None:
            out["expected_prefix_sha256"] = blob_store.validate_sha256_hex(self.expected_prefix_sha256)
        if self.save_post_replay_snapshot is not None:
            out["save_post_replay_snapshot"] = str(self.save_post_replay_snapshot)
        return out


class ExoDeflatedTurnInterventionSpecModel(StrictBase):
    arm: Literal["deflated", "random", "sham_deflate"] = "deflated"
    lane_index: StrictInt
    effective_seed: StrictInt
    gamma: JsonNum
    active_token_windows: list[tuple[StrictInt, StrictInt]] = Field(default_factory=list)
    lane_basis_vectors: list[list[JsonNum]] = Field(default_factory=list)
    lane_basis_sha256: StrictStr
    whitener_spec: Visit41DeflationWireSpecModel | None = None

    def to_wire(self) -> dict[str, Any]:
        g = float(self.gamma)
        allows_zero = self.arm in ("random", "sham_deflate")
        if not math.isfinite(g) or (allows_zero and g < 0.0) or ((not allows_zero) and g <= 0.0):
            raise ValueError(f"invalid intervention gamma {g} for arm {self.arm}")
        vecs = [[float(x) for x in r] for r in self.lane_basis_vectors]
        expected_sha = step_batcher.compute_lane_basis_sha256(vecs)
        sha = blob_store.validate_sha256_hex(self.lane_basis_sha256)
        if sha != expected_sha:
            raise ValueError(f"lane_basis_sha256 {sha} != {expected_sha}")
        out: dict[str, Any] = {
            "arm": str(self.arm),
            "lane_index": int(self.lane_index),
            "effective_seed": int(self.effective_seed),
            "gamma": g,
            "lane_basis_sha256": sha,
        }
        if self.active_token_windows:
            out["active_token_windows"] = [[int(lo), int(hi)] for lo, hi in self.active_token_windows]
        if vecs:
            out["lane_basis_vectors"] = vecs
        if self.whitener_spec is not None:
            out["whitener_spec"] = self.whitener_spec.to_wire()
        return out


class ReqReplayDeflatedTurn(StrictBase):
    op: Literal["replay_deflated_turn"]
    kv_slot: StrictStr | None = None
    spans: list[ReplaySuffixSpanModel]
    intervention: ExoDeflatedTurnInterventionSpecModel
    save_post_turn_snapshot: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "replay_deflated_turn",
            "spans": [sp.to_wire() for sp in self.spans],
            "intervention": self.intervention.to_wire(),
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.save_post_turn_snapshot is not None:
            out["save_post_turn_snapshot"] = str(self.save_post_turn_snapshot)
        return out


class ReqSpliceKvSlot(StrictBase):
    op: Literal["splice_kv_slot"]
    kv_slot: StrictStr | None = None
    splice: Collar4SpliceWireSpecModel
    replacement_spans: list[ReplaySuffixSpanModel] = Field(default_factory=list)
    save_post_splice_snapshot: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "splice_kv_slot",
            "splice": self.splice.to_wire(),
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.replacement_spans:
            out["replacement_spans"] = [sp.to_wire() for sp in self.replacement_spans]
        if self.save_post_splice_snapshot is not None:
            out["save_post_splice_snapshot"] = str(self.save_post_splice_snapshot)
        return out


class ReqCaptureVisit48Sidecar(StrictBase):
    op: Literal["capture_visit48_sidecar"]
    kv_slot: StrictStr | None = None
    output_safetensors_path: StrictStr | None = None
    emit_output_blob: StrictBool = False
    site_steps: list[StrictInt] = Field(default_factory=list)
    spans: list[ReplaySuffixSpanModel] = Field(default_factory=list)
    top_k_coda_logits: StrictInt = 0

    def to_wire(self) -> dict[str, Any]:
        validated_steps: list[int] = []
        for s in self.site_steps:
            coord = banks.visit_step_to_coord(int(s), banks.INKLING_2_MINI_3PASS)
            validated_steps.append(banks.coord_to_visit_step(coord, banks.INKLING_2_MINI_3PASS))
        out: dict[str, Any] = {
            "op": "capture_visit48_sidecar",
            "top_k_coda_logits": int(self.top_k_coda_logits),
        }
        if self.kv_slot is not None:
            out["kv_slot"] = banks._normalize_kv_slot_id(self.kv_slot)
        if self.output_safetensors_path is not None:
            out["output_safetensors_path"] = str(self.output_safetensors_path)
        if self.emit_output_blob:
            out["emit_output_blob"] = True
        if validated_steps:
            out["site_steps"] = validated_steps
        if self.spans:
            out["spans"] = [sp.to_wire() for sp in self.spans]
        return out


class ReqReloadCartridgeBundle(StrictBase):
    op: Literal["reload_cartridge_bundle"]
    cartridge_blob_sha256: StrictStr | None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None}
        if self.cartridge_blob_sha256 is not None:
            out["cartridge_blob_sha256"] = blob_store.validate_sha256_hex(self.cartridge_blob_sha256)
        return out


class ReqReloadCartridge(StrictBase):
    op: Literal["reload_cartridge"]
    cartridge_path: StrictStr | None
    expected_sha256: StrictStr | None = None
    expected_recurrent_shutter_sha256: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(exclude_unset=True)


class ReqCloneKvSlot(StrictBase):
    op: Literal["clone_kv_slot"]
    src_kv_slot: StrictStr
    dst_kv_slot: StrictStr
    dst_role_bank: StrictStr | None = None
    reprefill_spans: list[ReplaySuffixSpanModel] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": "clone_kv_slot",
            "src_kv_slot": str(self.src_kv_slot),
            "dst_kv_slot": str(self.dst_kv_slot),
        }
        if self.dst_role_bank is not None:
            out["dst_role_bank"] = _parse_and_reemit_bank(self.dst_role_bank)
        if self.reprefill_spans:
            out["reprefill_spans"] = [sp.to_wire() for sp in self.reprefill_spans]
        return out


class ReqDropKvSlot(StrictBase):
    op: Literal["drop_kv_slot"]
    kv_slot: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return {"op": "drop_kv_slot", "kv_slot": str(self.kv_slot)}


class ReqDropKvSlotsPrefix(StrictBase):
    op: Literal["drop_kv_slots_prefix"]
    prefix: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return {"op": "drop_kv_slots_prefix", "prefix": str(self.prefix)}


class ReqPageInactiveSlots(StrictBase):
    op: Literal["page_inactive_slots"]
    active_kv_slots: list[StrictStr]

    def to_wire(self) -> dict[str, Any]:
        return {
            "op": "page_inactive_slots",
            "active_kv_slots": [str(s) for s in self.active_kv_slots],
        }


WorkerRequestAdapter = TypeAdapter(
    Annotated[
        Union[
            ReqRuntimeMetadata,
            ReqEffectiveTokenizerChunk,
            ReqResetSession,
            ReqBeginTask,
            ReqPrefill,
            ReqSampleToken,
            ReqConsumeToken,
            ReqGenerateSpan,
            ReqGenerateSpanBatch,
            ReqGenerateDeflatedSiblings,
            ReqGenerateRawTokens,
            ReqGenerateRawTokensBatch,
            ReqInspectBf16Forward,
            ReqVerifyCausalForkSwap,
            ReqReplayFromSnapshot,
            ReqReplayDeflatedTurn,
            ReqSpliceKvSlot,
            ReqCaptureVisit48Sidecar,
            ReqReloadCartridgeBundle,
            ReqReloadCartridge,
            ReqCloneKvSlot,
            ReqDropKvSlot,
            ReqDropKvSlotsPrefix,
            ReqPageInactiveSlots,
        ],
        Field(discriminator="op"),
    ]
)


class CheckpointCompatibilityKeyModel(StrictBase):
    canonical_model_family: StrictStr
    checkpoint_config_sha256: StrictStr
    tokenizer_sha256: StrictStr
    compute_dtype: Literal["bfloat16", "float16", "float32"]
    git_tree_digest: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        if not self.canonical_model_family.strip():
            raise ValueError("Empty canonical_model_family")
        out: dict[str, Any] = {
            "canonical_model_family": str(self.canonical_model_family),
            "checkpoint_config_sha256": blob_store.validate_sha256_hex(self.checkpoint_config_sha256),
            "tokenizer_sha256": blob_store.validate_sha256_hex(self.tokenizer_sha256),
            "compute_dtype": str(self.compute_dtype),
        }
        if self.git_tree_digest is not None:
            out["git_tree_digest"] = blob_store.validate_sha256_hex(self.git_tree_digest)
        return out


class MeasuredWorkerHelloModel(StrictBase):
    canonical_model_family: StrictStr
    config_sha256: StrictStr
    tokenizer_sha256: StrictStr
    compute_dtype: Literal["bfloat16", "float16", "float32"]
    rmsnorm_convention: Literal["direct_weight", "one_plus_offset"]
    rms_norm_eps: JsonNum
    query_layout: Literal["plain", "interleaved_output_gate"]
    tie_word_embeddings: StrictBool
    hidden_size: StrictInt
    intermediate_size: StrictInt
    num_hidden_layers: StrictInt
    num_attention_heads: StrictInt
    num_key_value_heads: StrictInt
    head_dim: StrictInt
    vocab_size: StrictInt
    mounted_banks_sha256: StrictStr | None = None
    resident_pin_sha256: StrictStr | None = None
    recurrent_shutter_sha256: StrictStr | None = None
    eos_token_ids: list[StrictInt] = Field(default_factory=list)
    capabilities: list[StrictStr] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "canonical_model_family": str(self.canonical_model_family),
            "config_sha256": blob_store.validate_sha256_hex(self.config_sha256),
            "tokenizer_sha256": blob_store.validate_sha256_hex(self.tokenizer_sha256),
            "compute_dtype": str(self.compute_dtype),
            "rmsnorm_convention": str(self.rmsnorm_convention),
            "rms_norm_eps": float(self.rms_norm_eps),
            "query_layout": str(self.query_layout),
            "tie_word_embeddings": bool(self.tie_word_embeddings),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_hidden_layers": int(self.num_hidden_layers),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads),
            "head_dim": int(self.head_dim),
            "vocab_size": int(self.vocab_size),
        }
        if self.recurrent_shutter_sha256 is not None:
            out["recurrent_shutter_sha256"] = blob_store.validate_sha256_hex(self.recurrent_shutter_sha256)
        if self.resident_pin_sha256 is not None:
            out["resident_pin_sha256"] = blob_store.validate_sha256_hex(self.resident_pin_sha256)
        if self.mounted_banks_sha256 is not None:
            out["mounted_banks_sha256"] = blob_store.validate_sha256_hex(self.mounted_banks_sha256)
        if self.eos_token_ids:
            out["eos_token_ids"] = [int(t) for t in self.eos_token_ids]
        if self.capabilities:
            out["capabilities"] = sorted({str(c) for c in self.capabilities})
        return out


class QwenThinkingTokensModel(StrictBase):
    think_close: StrictInt
    im_end: StrictInt
    endoftext: StrictInt
    im_start: StrictInt


class RuntimeProvenanceModel(StrictBase):
    requested_model: StrictStr = ""
    resolved_model_family: StrictStr | None = None
    cartridge_model_family: StrictStr | None = None
    cartridge_sha256: StrictStr | None = None
    cartridge_path: StrictStr | None = None
    model_mismatch_override: StrictBool = False
    cartridge_mounted: StrictBool = False
    actual_model_loaded: StrictBool = False
    checkpoint_revision: StrictStr | None = None
    effective_tokenizer_sha256: StrictStr | None = None
    qwen_thinking_tokens: QwenThinkingTokensModel | None = None
    resolved_model_path: StrictStr | None = None
    device: StrictStr | None = None
    dtype: StrictStr | None = None
    numerical_backend_sha256: StrictStr | None = None
    compatibility_key: CheckpointCompatibilityKeyModel | None = None
    measured_hello: MeasuredWorkerHelloModel | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "requested_model": str(self.requested_model),
            "resolved_model_family": self.resolved_model_family,
            "cartridge_model_family": self.cartridge_model_family,
            "cartridge_sha256": (
                blob_store.validate_sha256_hex(self.cartridge_sha256)
                if self.cartridge_sha256 is not None
                else None
            ),
            "cartridge_path": self.cartridge_path,
            "model_mismatch_override": bool(self.model_mismatch_override),
            "cartridge_mounted": bool(self.cartridge_mounted),
            "actual_model_loaded": bool(self.actual_model_loaded),
            "checkpoint_revision": self.checkpoint_revision,
            "resolved_model_path": self.resolved_model_path,
            "device": self.device,
            "dtype": self.dtype,
        }
        if self.qwen_thinking_tokens is not None:
            out["qwen_thinking_tokens"] = self.qwen_thinking_tokens.model_dump()
        if self.effective_tokenizer_sha256 is not None:
            out["effective_tokenizer_sha256"] = blob_store.validate_sha256_hex(self.effective_tokenizer_sha256)
        if self.numerical_backend_sha256 is not None:
            out["numerical_backend_sha256"] = blob_store.validate_sha256_hex(self.numerical_backend_sha256)
        if self.compatibility_key is not None:
            out["compatibility_key"] = self.compatibility_key.to_wire()
        if self.measured_hello is not None:
            out["measured_hello"] = self.measured_hello.to_wire()
        return out


class CapturedLayerStateModel(StrictBase):
    pre_mlp: list[JsonNum]
    residual: list[JsonNum] | None = None

    def to_wire(self) -> dict[str, Any]:
        if any(not math.isfinite(float(x)) for x in self.pre_mlp):
            raise ValueError("Non-finite pre_mlp")
        out: dict[str, Any] = {"pre_mlp": [float(x) for x in self.pre_mlp]}
        if self.residual is not None:
            if any(not math.isfinite(float(x)) for x in self.residual):
                raise ValueError("Non-finite residual")
            out["residual"] = [float(x) for x in self.residual]
        return out


def _reemit_captured_layers(raw_map: dict[str, CapturedLayerStateModel]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, state in raw_map.items():
        if not banks._is_canonical_layer_key(k):
            raise ValueError(f"Non-canonical captured_layers key {k!r}")
        out[str(int(k))] = state.to_wire()
    return out


def _reemit_captured_sites(raw_map: dict[str, CapturedLayerStateModel]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, state in raw_map.items():
        site_key = _parse_and_reemit_site(k, enforce_topology=True)
        out[site_key] = state.to_wire()
    return out


class PenSpanRecordModel(StrictBase):
    thinking_budget_forced: StrictBool = False
    step_index: StrictInt
    phase: RelayPhaseLiteral
    pen: PenOwnerLiteral
    producer_bank: StrictStr | None = None
    consumer_bank: StrictStr
    text: StrictStr
    token_ids: list[StrictInt]

    def to_wire(self) -> dict[str, Any]:
        return {
            **({"thinking_budget_forced": True} if self.thinking_budget_forced else {}),
            "step_index": int(self.step_index),
            "phase": str(self.phase),
            "pen": str(self.pen),
            "producer_bank": (
                _parse_and_reemit_bank(self.producer_bank)
                if self.producer_bank is not None
                else None
            ),
            "consumer_bank": _parse_and_reemit_bank(self.consumer_bank),
            "text": str(self.text),
            "token_ids": [int(t) for t in self.token_ids],
        }


class ExoWireExpertFireRowModel(StrictBase):
    anchor_id: StrictInt
    anchor_kind: StrictStr
    visit_idx: StrictInt
    layer: StrictInt
    top8_ids: list[StrictInt]
    top8_weights: list[JsonNum]

    def to_wire(self) -> dict[str, Any]:
        if len(self.top8_ids) != 8 or len(self.top8_weights) != 8:
            raise ValueError("top8 arrays must have len 8")
        return {
            "anchor_id": int(self.anchor_id),
            "anchor_kind": step_batcher.normalize_anchor_kind(self.anchor_kind),
            "visit_idx": int(self.visit_idx),
            "layer": int(self.layer),
            "top8_ids": [int(i) for i in self.top8_ids],
            "top8_weights": [float(w) for w in self.top8_weights],
        }


class ExoWireAttnSpanRowModel(StrictBase):
    anchor_id: StrictInt
    anchor_kind: StrictStr
    visit_idx: StrictInt
    head_id: StrictInt
    span_kind: StrictStr
    attn_mass: JsonNum

    def to_wire(self) -> dict[str, Any]:
        return {
            "anchor_id": int(self.anchor_id),
            "anchor_kind": step_batcher.normalize_anchor_kind(self.anchor_kind),
            "visit_idx": int(self.visit_idx),
            "head_id": int(self.head_id),
            "span_kind": str(self.span_kind),
            "attn_mass": float(self.attn_mass),
        }


class ExoCursorSiteCaptureModel(StrictBase):
    turn_token_offset: StrictInt
    token_id: StrictInt
    captured_sites: dict[StrictStr, CapturedLayerStateModel] = Field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "turn_token_offset": int(self.turn_token_offset),
            "token_id": int(self.token_id),
        }
        if self.captured_sites:
            out["captured_sites"] = _reemit_captured_sites(self.captured_sites)
        return out


class ExoIsaTurnOutputModel(StrictBase):
    channel: StrictStr
    pre_plan_channel: StrictStr | None = None
    orient_thinking_md: StrictStr = ""
    plan_section_md: StrictStr | None = None
    raw_payload: StrictStr
    injected_hud: StrictStr | None = None
    thinking_truncated: StrictBool = False
    thinking_budget_forced: StrictBool = False
    payload_truncated: StrictBool = False
    spans: list[PenSpanRecordModel] = Field(default_factory=list)
    seq_len_after: StrictInt = 0
    captured_sites: dict[StrictStr, CapturedLayerStateModel] = Field(default_factory=dict)
    l23_clause_attn_mass: list[JsonNum] = Field(default_factory=list)
    v41_whitened_max_lag4_cos: JsonNum | None = None
    visit41_anchor_id: StrictInt | None = None
    states_blob_sha256: StrictStr | None = None
    opcode_logits_13: dict[StrictStr, JsonNum] = Field(default_factory=dict)
    opcode_margin_logits: JsonNum | None = None
    visit41_valid: StrictBool | None = None
    captured_anchor_kinds: list[StrictStr] = Field(default_factory=list)
    anchor_valid_mask: list[StrictBool] = Field(default_factory=list)
    anchor_mask: dict[StrictStr, StrictBool] = Field(default_factory=dict)
    anchor_ids_by_kind: dict[StrictStr, StrictInt] = Field(default_factory=dict)
    anchor_token_indices: dict[StrictStr, StrictInt] = Field(default_factory=dict)
    anchor_emitted_token_ids: dict[StrictStr, StrictInt] = Field(default_factory=dict)
    anchor_opcode_margins: dict[StrictStr, JsonNum | None] = Field(default_factory=dict)
    top8_expert_fires: list[ExoWireExpertFireRowModel] = Field(default_factory=list)
    attn_spans: list[ExoWireAttnSpanRowModel] = Field(default_factory=list)
    effective_seed: StrictInt | None = None
    discovery_arm: Literal["deflated", "random", "sham_deflate"] | None = None
    committed_kv_slot: StrictStr | None = None
    deflated_intervention: ExoDeflatedTurnInterventionSpecModel | None = None
    k_div_offset: StrictInt | None = None
    k_div_pre_cursor: ExoCursorSiteCaptureModel | None = None
    k_div_post_cursor: ExoCursorSiteCaptureModel | None = None
    turn_origin: Literal["stock", "deflated_sibling", "seeded_think", "guided_replay"] = "stock"

    def to_wire(self) -> dict[str, Any]:
        spans_wire = [sp.to_wire() for sp in self.spans]
        out: dict[str, Any] = {
            "channel": _parse_and_reemit_channel(self.channel),
            "orient_thinking_md": str(self.orient_thinking_md),
            "raw_payload": str(self.raw_payload),
            "thinking_truncated": bool(self.thinking_truncated),
            "spans": spans_wire,
            "seq_len_after": int(self.seq_len_after),
        }
        if self.pre_plan_channel is not None:
            out["pre_plan_channel"] = _parse_and_reemit_channel(self.pre_plan_channel)
        if self.plan_section_md is not None:
            out["plan_section_md"] = str(self.plan_section_md)
        if self.injected_hud is not None:
            out["injected_hud"] = str(self.injected_hud)
        if self.thinking_budget_forced:
            out["thinking_budget_forced"] = True
        if self.payload_truncated:
            out["payload_truncated"] = True
        if self.captured_sites:
            out["captured_sites"] = _reemit_captured_sites(self.captured_sites)
        if self.l23_clause_attn_mass:
            out["l23_clause_attn_mass"] = [float(x) for x in self.l23_clause_attn_mass]
        if self.v41_whitened_max_lag4_cos is not None:
            out["v41_whitened_max_lag4_cos"] = float(self.v41_whitened_max_lag4_cos)
        if self.visit41_anchor_id is not None:
            out["visit41_anchor_id"] = int(self.visit41_anchor_id)
        if self.states_blob_sha256 is not None:
            out["states_blob_sha256"] = blob_store.validate_sha256_hex(self.states_blob_sha256)
        if self.opcode_logits_13:
            out["opcode_logits_13"] = {
                _parse_and_reemit_channel(k): float(v)
                for k, v in self.opcode_logits_13.items()
            }
        if self.opcode_margin_logits is not None:
            out["opcode_margin_logits"] = float(self.opcode_margin_logits)
        if self.visit41_valid is not None:
            out["visit41_valid"] = bool(self.visit41_valid)
        if self.captured_anchor_kinds:
            out["captured_anchor_kinds"] = [
                step_batcher.normalize_anchor_kind(k) for k in self.captured_anchor_kinds
            ]
        if self.anchor_valid_mask:
            out["anchor_valid_mask"] = [bool(x) for x in self.anchor_valid_mask]
        if self.anchor_mask:
            out["anchor_mask"] = {
                step_batcher.normalize_anchor_kind(k): bool(v) for k, v in self.anchor_mask.items()
            }
        if self.anchor_ids_by_kind:
            out["anchor_ids_by_kind"] = {
                step_batcher.normalize_anchor_kind(k): int(v) for k, v in self.anchor_ids_by_kind.items()
            }
        if self.anchor_token_indices:
            out["anchor_token_indices"] = {
                step_batcher.normalize_anchor_kind(k): int(v) for k, v in self.anchor_token_indices.items()
            }
        if self.anchor_emitted_token_ids:
            out["anchor_emitted_token_ids"] = {
                step_batcher.normalize_anchor_kind(k): int(v)
                for k, v in self.anchor_emitted_token_ids.items()
            }
        if self.anchor_opcode_margins:
            out["anchor_opcode_margins"] = {
                step_batcher.normalize_anchor_kind(k): (None if v is None else float(v))
                for k, v in self.anchor_opcode_margins.items()
            }
        if self.top8_expert_fires:
            out["top8_expert_fires"] = [r.to_wire() for r in self.top8_expert_fires]
        if self.attn_spans:
            out["attn_spans"] = [r.to_wire() for r in self.attn_spans]
        if self.effective_seed is not None:
            out["effective_seed"] = int(self.effective_seed)
        if self.discovery_arm is not None:
            out["discovery_arm"] = str(self.discovery_arm)
        if self.committed_kv_slot is not None:
            out["committed_kv_slot"] = banks._normalize_kv_slot_id(self.committed_kv_slot)
        if self.deflated_intervention is not None:
            out["deflated_intervention"] = self.deflated_intervention.to_wire()
        if self.k_div_offset is not None:
            out["k_div_offset"] = int(self.k_div_offset)
        if self.k_div_pre_cursor is not None:
            out["k_div_pre_cursor"] = self.k_div_pre_cursor.to_wire()
        if self.k_div_post_cursor is not None:
            out["k_div_post_cursor"] = self.k_div_post_cursor.to_wire()
        if self.turn_origin != "stock":
            out["turn_origin"] = str(self.turn_origin)
        return out


class ExoDeflatedSiblingsReplyModel(StrictBase):
    siblings: list[ExoIsaTurnOutputModel]
    stem_token_counts: list[StrictInt]
    basis_rank: StrictInt
    shared_prefix_seq_len: StrictInt
    max_pairwise_whitened_abs_cos: JsonNum
    discovery_arm: Literal["deflated", "random", "sham_deflate"] = "deflated"
    basis_safetensors_path: StrictStr | None = None
    basis_vectors: list[list[JsonNum]] = Field(default_factory=list)
    basis_blob_sha256: StrictStr | None = None
    baseline_k_div_cursors: list[ExoCursorSiteCaptureModel] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        if len(self.siblings) != len(self.stem_token_counts):
            raise ValueError("siblings/stem_token_counts length mismatch")
        if self.basis_rank > len(self.siblings):
            raise ValueError("basis_rank > len(siblings)")
        if self.basis_vectors and len(self.basis_vectors) != self.basis_rank:
            raise ValueError("basis_vectors length != basis_rank")
        out: dict[str, Any] = {
            "siblings": [s.to_wire() for s in self.siblings],
            "stem_token_counts": [int(c) for c in self.stem_token_counts],
            "basis_rank": int(self.basis_rank),
            "shared_prefix_seq_len": int(self.shared_prefix_seq_len),
            "max_pairwise_whitened_abs_cos": float(self.max_pairwise_whitened_abs_cos),
        }
        if self.discovery_arm != "deflated":
            out["discovery_arm"] = str(self.discovery_arm)
        if self.basis_safetensors_path is not None:
            out["basis_safetensors_path"] = str(self.basis_safetensors_path)
        if self.basis_vectors:
            out["basis_vectors"] = [[float(x) for x in r] for r in self.basis_vectors]
        if self.basis_blob_sha256 is not None:
            out["basis_blob_sha256"] = blob_store.validate_sha256_hex(self.basis_blob_sha256)
        if self.baseline_k_div_cursors:
            out["baseline_k_div_cursors"] = [c.to_wire() for c in self.baseline_k_div_cursors]
        return out


class RespEffectiveTokenizerChunk(StrictBase):
    status: Literal["effective_tokenizer_chunk"]
    total_bytes: StrictInt = Field(gt=0)
    hex: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump()


class RespRuntimeMetadata(StrictBase):
    status: Literal["runtime_metadata"]
    provenance: RuntimeProvenanceModel
    available_banks: list[StrictStr] = Field(default_factory=list)
    executable_ready: StrictBool = False
    installed_substrate: dict[str, Any] | None = None
    mount_epoch: StrictInt | None = None
    worker_pid: StrictInt | None = None
    frontier_max_batch_size: StrictInt | None = None

    def to_wire(self) -> dict[str, Any]:
        banks_out = sorted(
            {_parse_and_reemit_bank(b, forbid_base=True) for b in self.available_banks}
        )
        out: dict[str, Any] = {
            "status": "runtime_metadata",
            "provenance": self.provenance.to_wire(),
        }
        if banks_out:
            out["available_banks"] = banks_out
        if self.executable_ready:
            out["executable_ready"] = True
        if self.mount_epoch is not None:
            out["mount_epoch"] = self.mount_epoch
        if self.worker_pid is not None:
            out["worker_pid"] = self.worker_pid
        if self.frontier_max_batch_size is not None:
            out["frontier_max_batch_size"] = self.frontier_max_batch_size
        if self.installed_substrate is not None:
            out["installed_substrate"] = self.installed_substrate
        return out


class RespPrefilled(StrictBase):
    status: Literal["prefilled"]
    token_ids: list[StrictInt]
    captured_layers: dict[StrictStr, CapturedLayerStateModel] = Field(default_factory=dict)
    captured_sites: dict[StrictStr, CapturedLayerStateModel] = Field(default_factory=dict)
    top_token_ids: list[StrictInt] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "prefilled",
            "token_ids": [int(t) for t in self.token_ids],
        }
        if self.captured_layers:
            out["captured_layers"] = _reemit_captured_layers(self.captured_layers)
        if self.captured_sites:
            out["captured_sites"] = _reemit_captured_sites(self.captured_sites)
        if self.top_token_ids:
            out["top_token_ids"] = [int(t) for t in self.top_token_ids]
        return out


class RespSampledToken(StrictBase):
    status: Literal["sampled_token"]
    token_id: StrictInt
    token_piece: StrictStr
    token_ids: list[StrictInt] = Field(default_factory=list)
    top_token_ids: list[StrictInt] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "sampled_token",
            "token_id": int(self.token_id),
            "token_piece": str(self.token_piece),
            "token_ids": [int(t) for t in self.token_ids],
        }
        if self.top_token_ids:
            out["top_token_ids"] = [int(t) for t in self.top_token_ids]
        return out


class RespConsumedToken(StrictBase):
    status: Literal["consumed_token"]
    token_ids: list[StrictInt] = Field(default_factory=list)
    captured_layers: dict[StrictStr, CapturedLayerStateModel] = Field(default_factory=dict)
    captured_sites: dict[StrictStr, CapturedLayerStateModel] = Field(default_factory=dict)
    top_token_ids: list[StrictInt] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "consumed_token",
            "token_ids": [int(t) for t in self.token_ids],
        }
        if self.captured_layers:
            out["captured_layers"] = _reemit_captured_layers(self.captured_layers)
        if self.captured_sites:
            out["captured_sites"] = _reemit_captured_sites(self.captured_sites)
        if self.top_token_ids:
            out["top_token_ids"] = [int(t) for t in self.top_token_ids]
        return out


class RespGeneratedSpan(ExoIsaTurnOutputModel):
    status: Literal["generated_span"]

    def to_wire(self) -> dict[str, Any]:
        return {"status": "generated_span", **super().to_wire()}


class RespGeneratedSpanBatch(StrictBase):
    status: Literal["generated_span_batch"]
    outputs: list[ExoIsaTurnOutputModel]

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "generated_span_batch",
            "outputs": [o.to_wire() for o in self.outputs],
        }


class SpanBatchCommittedOutcomeModel(StrictBase):
    outcome: Literal["committed"]
    slot_id: StrictStr
    output: ExoIsaTurnOutputModel

    def to_wire(self) -> dict[str, Any]:
        return {
            "outcome": "committed",
            "slot_id": str(self.slot_id),
            "output": self.output.to_wire(),
        }


class RespThinkingBudgetAborted(StrictBase):
    status: Literal["thinking_budget_aborted"]
    phase: Literal["ThinkingBody", "PlanBody"]
    budget: StrictInt
    slot_id: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class SpanBatchThinkingBudgetAborted(StrictBase):
    outcome: Literal["thinking_budget_aborted"]
    phase: Literal["ThinkingBody", "PlanBody"]
    budget: StrictInt
    slot_id: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump()


class SpanBatchFailedOutcomeModel(StrictBase):
    outcome: Literal["failed"]
    slot_id: StrictStr
    error: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return {
            "outcome": "failed",
            "slot_id": str(self.slot_id),
            "error": str(self.error),
        }


SpanBatchMemberOutcomeUnion = Annotated[
    Union[SpanBatchCommittedOutcomeModel, SpanBatchFailedOutcomeModel, SpanBatchThinkingBudgetAborted],
    Field(discriminator="outcome"),
]


class RespGeneratedSpanBatchPartial(StrictBase):
    status: Literal["generated_span_batch_partial"]
    outcomes: list[SpanBatchMemberOutcomeUnion]

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "generated_span_batch_partial",
            "outcomes": [o.to_wire() for o in self.outcomes],
        }


class StopTokenModel(StrictBase):
    kind: Literal["stop_token"]
    token_id: StrictInt


class StopDelimiterModel(StrictBase):
    kind: Literal["stop_delimiter"]


class LengthCapModel(StrictBase):
    kind: Literal["length_cap_censored"]


GenerationStopReasonModel = Annotated[
    Union[StopTokenModel, StopDelimiterModel, LengthCapModel], Field(discriminator="kind")
]


class QwenSiblingOutcomeModel(StrictBase):
    lane_index: StrictInt = 0
    is_unperturbed_reference: StrictBool = False
    emitted_token_ids: list[StrictInt]
    text: StrictStr = ""
    stop_reason: GenerationStopReasonModel
    stem_token_count: StrictInt = 0
    persisted_kv_slot: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lane_index": int(self.lane_index),
            "emitted_token_ids": [int(t) for t in self.emitted_token_ids],
            "text": str(self.text),
            "stop_reason": self.stop_reason.model_dump(),
            "stem_token_count": int(self.stem_token_count),
        }
        if self.is_unperturbed_reference:
            out["is_unperturbed_reference"] = True
        if self.persisted_kv_slot is not None:
            out["persisted_kv_slot"] = banks._normalize_kv_slot_id(self.persisted_kv_slot)
        return out


class PairwiseSiblingDivergenceModel(StrictBase):
    lane_a: StrictInt
    lane_b: StrictInt
    k_div: StrictInt | None = None
    verdict: Literal["diverged", "strict_prefix", "identical_no_divergence"]

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lane_a": int(self.lane_a),
            "lane_b": int(self.lane_b),
            "verdict": str(self.verdict),
        }
        if self.k_div is not None:
            out["k_div"] = int(self.k_div)
        return out


class RespGeneratedDeflatedSiblings(StrictBase):
    status: Literal["generated_deflated_siblings"]
    siblings: list[ExoIsaTurnOutputModel] | None = None
    qwen_siblings: list[QwenSiblingOutcomeModel] | None = None
    stem_token_counts: list[StrictInt] = Field(default_factory=list)
    rank_valid_mask: list[StrictBool] = Field(default_factory=list)
    pairwise_cursors: list[PairwiseSiblingDivergenceModel] = Field(default_factory=list)
    basis_rank: StrictInt
    shared_prefix_seq_len: StrictInt
    max_pairwise_whitened_abs_cos: JsonNum
    pin_subspace_rank: StrictInt | None = None
    pin_token_indices: list[StrictInt] = Field(default_factory=list)
    max_pin_basis_abs_cos: JsonNum | None = None
    persisted_kv_slots: list[StrictStr | None] = Field(default_factory=list)
    discovery_arm: Literal["deflated", "random", "sham_deflate"] = "deflated"
    basis_safetensors_path: StrictStr | None = None
    basis_sha256: StrictStr | None = None
    basis_vectors: list[list[JsonNum]] = Field(default_factory=list)
    basis_blob_sha256: StrictStr | None = None
    baseline_k_div_cursors: list[ExoCursorSiteCaptureModel] = Field(default_factory=list)
    sidecar_safetensors_path: StrictStr | None = None
    sidecar_sha256: StrictStr | None = None
    sidecar_blob_sha256: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        if (self.siblings is None) == (self.qwen_siblings is None):
            raise ValueError("generated_deflated_siblings requires exactly one of siblings or qwen_siblings")
        if self.qwen_siblings is not None:
            out: dict[str, Any] = {
                "status": "generated_deflated_siblings",
                "qwen_siblings": [s.to_wire() for s in self.qwen_siblings],
                "rank_valid_mask": [bool(v) for v in self.rank_valid_mask],
                "basis_rank": int(self.basis_rank),
                "shared_prefix_seq_len": int(self.shared_prefix_seq_len),
                "max_pairwise_whitened_abs_cos": float(self.max_pairwise_whitened_abs_cos),
            }
            if self.pin_subspace_rank is not None:
                out["pin_subspace_rank"] = int(self.pin_subspace_rank)
            if self.pin_token_indices:
                out["pin_token_indices"] = [int(i) for i in self.pin_token_indices]
            if self.max_pin_basis_abs_cos is not None:
                out["max_pin_basis_abs_cos"] = float(self.max_pin_basis_abs_cos)
            if self.persisted_kv_slots:
                out["persisted_kv_slots"] = [
                    (banks._normalize_kv_slot_id(s) if s is not None else None)
                    for s in self.persisted_kv_slots
                ]
            if self.pairwise_cursors:
                out["pairwise_cursors"] = [p.to_wire() for p in self.pairwise_cursors]
            if self.basis_safetensors_path is not None:
                out["basis_safetensors_path"] = str(self.basis_safetensors_path)
            if self.basis_sha256 is not None:
                out["basis_sha256"] = blob_store.validate_sha256_hex(self.basis_sha256)
            if self.basis_blob_sha256 is not None:
                out["basis_blob_sha256"] = blob_store.validate_sha256_hex(self.basis_blob_sha256)
            if self.sidecar_safetensors_path is not None:
                out["sidecar_safetensors_path"] = str(self.sidecar_safetensors_path)
            if self.sidecar_sha256 is not None:
                out["sidecar_sha256"] = blob_store.validate_sha256_hex(self.sidecar_sha256)
            if self.sidecar_blob_sha256 is not None:
                out["sidecar_blob_sha256"] = blob_store.validate_sha256_hex(self.sidecar_blob_sha256)
            return out
        assert self.siblings is not None
        exo = ExoDeflatedSiblingsReplyModel(
            siblings=self.siblings,
            stem_token_counts=self.stem_token_counts,
            basis_rank=self.basis_rank,
            shared_prefix_seq_len=self.shared_prefix_seq_len,
            max_pairwise_whitened_abs_cos=self.max_pairwise_whitened_abs_cos,
            discovery_arm=self.discovery_arm,
            basis_safetensors_path=self.basis_safetensors_path,
            basis_vectors=self.basis_vectors,
            basis_blob_sha256=self.basis_blob_sha256,
            baseline_k_div_cursors=self.baseline_k_div_cursors,
        )
        return {"status": "generated_deflated_siblings", **exo.to_wire()}


class RespGeneratedRawTokens(StrictBase):
    status: Literal["generated_raw_tokens"]
    emitted_token_ids: list[StrictInt]
    text: StrictStr = ""
    stop_reason: GenerationStopReasonModel
    seq_len_after: StrictInt = 0

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": [int(t) for t in self.emitted_token_ids],
            "text": str(self.text),
            "stop_reason": self.stop_reason.model_dump(),
            "seq_len_after": int(self.seq_len_after),
        }
        return out


class RawTokensBatchItemModel(StrictBase):
    emitted_token_ids: list[StrictInt]
    text: StrictStr = ""
    stop_reason: GenerationStopReasonModel
    seq_len_after: StrictInt = 0

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "emitted_token_ids": [int(t) for t in self.emitted_token_ids],
            "text": str(self.text),
            "stop_reason": self.stop_reason.model_dump(),
            "seq_len_after": int(self.seq_len_after),
        }
        return out


class RespGeneratedRawTokensBatch(StrictBase):
    status: Literal["generated_raw_tokens_batch"]
    items: list[RawTokensBatchItemModel]

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "generated_raw_tokens_batch",
            "items": [item.to_wire() for item in self.items],
        }


class Bf16LayerForwardInspectionModel(StrictBase):
    gate_max: JsonNum
    gate_min: JsonNum
    up_l2: JsonNum
    down_write_l2: JsonNum
    exact_zero_fraction: JsonNum
    signed_neg_zero_fraction: JsonNum | None = None
    appended_slot_gate_max: JsonNum | None = None
    appended_slot_down_write_l2: JsonNum | None = None
    layer_inputs_f32: list[list[JsonNum]] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gate_max": float(self.gate_max),
            "gate_min": float(self.gate_min),
            "up_l2": float(self.up_l2),
            "down_write_l2": float(self.down_write_l2),
            "exact_zero_fraction": float(self.exact_zero_fraction),
        }
        if self.signed_neg_zero_fraction is not None:
            out["signed_neg_zero_fraction"] = float(self.signed_neg_zero_fraction)
        if self.appended_slot_gate_max is not None:
            out["appended_slot_gate_max"] = float(self.appended_slot_gate_max)
        if self.appended_slot_down_write_l2 is not None:
            out["appended_slot_down_write_l2"] = float(self.appended_slot_down_write_l2)
        if self.layer_inputs_f32:
            out["layer_inputs_f32"] = [[float(v) for v in row] for row in self.layer_inputs_f32]
        return out


class TopTokenLogitModel(StrictBase):
    token_id: StrictInt
    logit: JsonNum

    def to_wire(self) -> dict[str, Any]:
        return {"token_id": int(self.token_id), "logit": float(self.logit)}


class RespInspectedBf16Forward(StrictBase):
    status: Literal["inspected_bf16_forward"]
    layers: dict[StrictStr, Bf16LayerForwardInspectionModel] = Field(default_factory=dict)
    next_token_top_logits: list[TopTokenLogitModel] = Field(default_factory=list)
    full_logits_sha256: StrictStr = ""
    full_logits_linf: JsonNum = 0.0
    argmax_token_id: StrictInt = 0

    def to_wire(self) -> dict[str, Any]:
        layers_out: dict[str, Any] = {}
        for k, v in self.layers.items():
            if not banks._is_canonical_layer_key(k):
                raise ValueError(f"Non-canonical layer key {k!r}")
            layers_out[str(int(k))] = v.to_wire()
        return {
            "status": "inspected_bf16_forward",
            "layers": layers_out,
            "next_token_top_logits": [x.to_wire() for x in self.next_token_top_logits],
            "full_logits_sha256": str(self.full_logits_sha256),
            "full_logits_linf": float(self.full_logits_linf),
            "argmax_token_id": int(self.argmax_token_id),
        }


class CausalSwapArmWireResultModel(StrictBase):
    arm_name: StrictStr
    next_action_margin: JsonNum
    margin_shift_vs_stock: JsonNum
    next_action_argmax_id: StrictInt
    perturbation_l2_norm: JsonNum
    emitted_token_ids: list[StrictInt] = Field(default_factory=list)
    stop_reason: GenerationStopReasonModel
    forced_first_action_tail_ids: list[StrictInt] = Field(default_factory=list)
    forced_tail_matches_stock: StrictBool

    def to_wire(self) -> dict[str, Any]:
        return {
            "arm_name": str(self.arm_name),
            "next_action_margin": float(self.next_action_margin),
            "margin_shift_vs_stock": float(self.margin_shift_vs_stock),
            "next_action_argmax_id": int(self.next_action_argmax_id),
            "perturbation_l2_norm": float(self.perturbation_l2_norm),
            "emitted_token_ids": [int(t) for t in self.emitted_token_ids],
            "stop_reason": self.stop_reason.model_dump(),
            "forced_first_action_tail_ids": [int(t) for t in self.forced_first_action_tail_ids],
            "forced_tail_matches_stock": bool(self.forced_tail_matches_stock),
        }


class DirectionalDonorSwapWireSummaryModel(StrictBase):
    direction_label: StrictStr
    layer_idx: StrictInt
    action_window_positions: list[StrictInt] = Field(default_factory=list)
    filler_window_positions: list[StrictInt] = Field(default_factory=list)
    stock_state_repeatable_max_abs_diff: JsonNum
    arms: dict[StrictStr, CausalSwapArmWireResultModel] = Field(default_factory=dict)
    causal_selectivity_passed: StrictBool

    def to_wire(self) -> dict[str, Any]:
        return {
            "direction_label": str(self.direction_label),
            "layer_idx": int(self.layer_idx),
            "action_window_positions": [int(p) for p in self.action_window_positions],
            "filler_window_positions": [int(p) for p in self.filler_window_positions],
            "stock_state_repeatable_max_abs_diff": float(self.stock_state_repeatable_max_abs_diff),
            "arms": {str(k): v.to_wire() for k, v in self.arms.items()},
            "causal_selectivity_passed": bool(self.causal_selectivity_passed),
        }


class RespCausalForkSwapVerified(StrictBase):
    status: Literal["causal_fork_swap_verified"]
    layer_idx: StrictInt
    is_verified_causal_fork: StrictBool
    a_from_b: DirectionalDonorSwapWireSummaryModel
    b_from_a: DirectionalDonorSwapWireSummaryModel

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "causal_fork_swap_verified",
            "layer_idx": int(self.layer_idx),
            "is_verified_causal_fork": bool(self.is_verified_causal_fork),
            "a_from_b": self.a_from_b.to_wire(),
            "b_from_a": self.b_from_a.to_wire(),
        }


class RespReplayedFromSnapshot(StrictBase):
    status: Literal["replayed_from_snapshot"]
    snapshot_id: StrictStr
    prefix_unchanged_tokens: StrictInt
    replayed_suffix_tokens: StrictInt
    seq_len_after: StrictInt

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "replayed_from_snapshot",
            "snapshot_id": str(self.snapshot_id),
            "prefix_unchanged_tokens": int(self.prefix_unchanged_tokens),
            "replayed_suffix_tokens": int(self.replayed_suffix_tokens),
            "seq_len_after": int(self.seq_len_after),
        }


class RespReplayedDeflatedTurn(StrictBase):
    status: Literal["replayed_deflated_turn"]
    seq_len_after: StrictInt

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "replayed_deflated_turn",
            "seq_len_after": int(self.seq_len_after),
        }


class RespKvSlotSpliced(StrictBase):
    status: Literal["kv_slot_spliced"]
    regime: StrictStr
    prefix_unchanged_tokens: StrictInt
    old_suffix_start_token: StrictInt
    new_suffix_start_token: StrictInt
    collar_recompute_tokens: StrictInt
    tokens_saved: StrictInt
    seq_len_after: StrictInt = 0

    def to_wire(self) -> dict[str, Any]:
        reg = banks.SpliceRegime(self.regime)
        return {
            "status": "kv_slot_spliced",
            "regime": reg.value,
            "prefix_unchanged_tokens": int(self.prefix_unchanged_tokens),
            "old_suffix_start_token": int(self.old_suffix_start_token),
            "new_suffix_start_token": int(self.new_suffix_start_token),
            "collar_recompute_tokens": int(self.collar_recompute_tokens),
            "tokens_saved": int(self.tokens_saved),
            "seq_len_after": int(self.seq_len_after),
        }


class RespCapturedVisit48Sidecar(StrictBase):
    status: Literal["captured_visit48_sidecar"]
    output_safetensors_path: StrictStr | None = ""
    output_blob_sha256: StrictStr | None = None
    schema_version: StrictStr
    num_tokens: StrictInt
    num_visit_steps: StrictInt
    sha256: StrictStr

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "captured_visit48_sidecar",
            "output_safetensors_path": "" if self.output_safetensors_path is None else str(self.output_safetensors_path),
            "schema_version": str(self.schema_version),
            "num_tokens": int(self.num_tokens),
            "num_visit_steps": int(self.num_visit_steps),
            "sha256": blob_store.validate_sha256_hex(self.sha256),
        }
        if self.output_blob_sha256 is not None:
            out["output_blob_sha256"] = blob_store.validate_sha256_hex(self.output_blob_sha256)
        return out


class RespKvSlotCloned(StrictBase):
    status: Literal["kv_slot_cloned"]
    src_kv_slot: StrictStr
    dst_kv_slot: StrictStr
    existed: StrictBool = False
    reprefilled: StrictBool = False
    seq_len: StrictInt = 0
    prefix_sha256: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "kv_slot_cloned",
            "src_kv_slot": str(self.src_kv_slot),
            "dst_kv_slot": str(self.dst_kv_slot),
            "existed": bool(self.existed),
            "reprefilled": bool(self.reprefilled),
            "seq_len": int(self.seq_len),
        }
        if self.prefix_sha256 is not None:
            out["prefix_sha256"] = blob_store.validate_sha256_hex(self.prefix_sha256)
        return out


class RespKvSlotDropped(StrictBase):
    status: Literal["kv_slot_dropped"]
    kv_slot: StrictStr
    existed: StrictBool = False

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "kv_slot_dropped",
            "kv_slot": str(self.kv_slot),
            "existed": bool(self.existed),
        }


class RespDroppedKvSlots(StrictBase):
    status: Literal["dropped_kv_slots"]
    dropped_slots: list[StrictStr] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "dropped_kv_slots",
            "dropped_slots": [str(s) for s in self.dropped_slots],
        }


class RespInactiveSlotsPaged(StrictBase):
    status: Literal["inactive_slots_paged"]
    paged_to_cpu_slots: list[StrictStr] = Field(default_factory=list)
    resident_gpu_slots: list[StrictStr] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        return {
            "status": "inactive_slots_paged",
            "paged_to_cpu_slots": [str(s) for s in self.paged_to_cpu_slots],
            "resident_gpu_slots": [str(s) for s in self.resident_gpu_slots],
        }


class RespError(StrictBase):
    status: Literal["error"]
    message: StrictStr
    error_kind: Literal["request_error", "slot_poisoned", "stale_mount_epoch", "worker_poisoned", "other"] | None = None

    def to_wire(self) -> dict[str, Any]:
        out = {"status": "error", "message": str(self.message)}
        if self.error_kind is not None:
            out["error_kind"] = self.error_kind
        return out


class RespUnknownOp(StrictBase):
    status: Literal["unknown_op"]
    op: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return {"status": "unknown_op", "op": str(self.op)}


WorkerResponseAdapter = TypeAdapter(
    Annotated[
        Union[
            RespRuntimeMetadata,
            RespEffectiveTokenizerChunk,
            RespPrefilled,
            RespSampledToken,
            RespConsumedToken,
            RespGeneratedSpan,
            RespGeneratedSpanBatch,
            RespGeneratedSpanBatchPartial,
            RespThinkingBudgetAborted,
            RespGeneratedDeflatedSiblings,
            RespGeneratedRawTokens,
            RespGeneratedRawTokensBatch,
            RespInspectedBf16Forward,
            RespCausalForkSwapVerified,
            RespReplayedFromSnapshot,
            RespReplayedDeflatedTurn,
            RespKvSlotSpliced,
            RespCapturedVisit48Sidecar,
            RespKvSlotCloned,
            RespKvSlotDropped,
            RespDroppedKvSlots,
            RespInactiveSlotsPaged,
            RespError,
            RespUnknownOp,
        ],
        Field(discriminator="status"),
    ]
)


class NamedTokenSpanModel(StrictBase):
    span_kind: StrictStr
    start_token: StrictInt
    end_token: StrictInt

    @model_validator(mode="after")
    def _validate_interval(self) -> "NamedTokenSpanModel":
        if self.start_token < 0 or self.end_token < self.start_token:
            raise ValueError(
                f"NamedTokenSpan {self.span_kind!r} start_token ({self.start_token}) > end_token ({self.end_token})"
            )
        return self

    def to_wire(self) -> dict[str, Any]:
        return {
            "span_kind": str(self.span_kind),
            "start_token": int(self.start_token),
            "end_token": int(self.end_token),
        }


def _validate_hinge_anchor_kind(raw: str) -> str:
    norm = bundle_io.normalize_anchor_kind(raw)
    return banks.AnchorKind(norm).value


class CaptureSpecItemModel(StrictBase):
    item_id: StrictStr
    habitat: StrictStr = ""
    prompt_wire: StrictStr | None = None
    prompt_token_ids: list[StrictInt] = Field(default_factory=list)
    named_token_spans: list[NamedTokenSpanModel] = Field(default_factory=list)
    anchor_kinds: list[StrictStr] = Field(default_factory=list)
    anchor_token_offsets: list[StrictInt] = Field(default_factory=list)
    rollout_max_tokens: StrictInt | None = None
    effort: StrictInt
    sampling: ExoSamplingParamsModel | None = None
    parent_item_id: StrictStr | None = None
    actor_id: StrictStr | None = None
    role_stance: StrictStr | None = None
    turn_seq: StrictInt | None = None
    exit_code: StrictInt | None = None
    mutated: StrictBool | None = None
    h0_pass: StrictBool | None = None
    obs_preview: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        spans_wire = [sp.to_wire() for sp in self.named_token_spans]
        max_end = max((sp["end_token"] for sp in spans_wire), default=8)
        _ = capture_runner.resolve_semantic_spans(
            [1] * max(1, max_end), spans_wire, prompt_len=max(1, max_end)
        )
        out: dict[str, Any] = {
            "item_id": str(self.item_id),
            "habitat": str(self.habitat),
            "effort": _parse_and_reemit_effort_milli(self.effort),
        }
        if self.sampling is not None:
            out["sampling"] = self.sampling.to_wire()
        if self.prompt_wire is not None:
            out["prompt_wire"] = str(self.prompt_wire)
        if self.prompt_token_ids:
            out["prompt_token_ids"] = [_validate_patchable_tid(t) for t in self.prompt_token_ids]
        if spans_wire:
            out["named_token_spans"] = spans_wire
        if self.anchor_kinds:
            out["anchor_kinds"] = [_validate_hinge_anchor_kind(k) for k in self.anchor_kinds]
        if self.anchor_token_offsets:
            if any(o < 0 for o in self.anchor_token_offsets):
                raise ValueError("Negative anchor_token_offset")
            out["anchor_token_offsets"] = [int(o) for o in self.anchor_token_offsets]
        if self.rollout_max_tokens is not None:
            if self.rollout_max_tokens < 0:
                raise ValueError("Negative rollout_max_tokens")
            out["rollout_max_tokens"] = int(self.rollout_max_tokens)
        if self.parent_item_id is not None:
            out["parent_item_id"] = str(self.parent_item_id)
        if self.actor_id is not None:
            out["actor_id"] = str(self.actor_id)
        if self.role_stance is not None:
            out["role_stance"] = _parse_and_reemit_role_stance(self.role_stance)
        if self.turn_seq is not None:
            out["turn_seq"] = int(self.turn_seq)
        if self.exit_code is not None:
            out["exit_code"] = int(self.exit_code)
        if self.mutated is not None:
            out["mutated"] = bool(self.mutated)
        if self.h0_pass is not None:
            out["h0_pass"] = bool(self.h0_pass)
        if self.obs_preview is not None:
            out["obs_preview"] = str(self.obs_preview)
        return out


class CaptureSpecManifestModel(StrictBase):
    items: list[CaptureSpecItemModel]
    anchor_kinds: list[StrictStr] = Field(default_factory=list)
    out_dir: StrictStr
    site_steps: list[StrictInt] = Field(default_factory=list)
    seed: StrictInt | None = None

    def to_wire(self) -> dict[str, Any]:
        if not self.items:
            raise ValueError("CaptureSpecManifest.items must be non-empty")
        steps_out: list[int] = []
        for s in self.site_steps:
            coord = banks.visit_step_to_coord(int(s), banks.INKLING_2_MINI_3PASS)
            steps_out.append(banks.coord_to_visit_step(coord, banks.INKLING_2_MINI_3PASS))
        out: dict[str, Any] = {
            "items": [it.to_wire() for it in self.items],
            "out_dir": str(self.out_dir),
        }
        if self.anchor_kinds:
            out["anchor_kinds"] = [_validate_hinge_anchor_kind(k) for k in self.anchor_kinds]
        if steps_out:
            out["site_steps"] = steps_out
        if self.seed is not None:
            if not (0 <= self.seed <= 0xFFFF_FFFF_FFFF_FFFF):
                raise ValueError("seed out of u64")
            out["seed"] = int(self.seed)
        return out


class ArmWeightsStock(StrictBase):
    kind: Literal["unpatched_stock"]

    def to_wire(self) -> dict[str, Any]:
        return {"kind": "unpatched_stock"}


class ArmWeightsOverlay(StrictBase):
    kind: Literal["safetensors_overlay"]
    safetensors_path: StrictStr
    is_delta: StrictBool = False

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "safetensors_overlay",
            "safetensors_path": str(self.safetensors_path),
            "is_delta": bool(self.is_delta),
        }


class ArmWeightsCartridge(StrictBase):
    kind: Literal["cartridge_manifest"]
    manifest_path: StrictStr

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "cartridge_manifest",
            "manifest_path": str(self.manifest_path),
        }


ArmWeightsUnion = Annotated[
    Union[ArmWeightsStock, ArmWeightsOverlay, ArmWeightsCartridge],
    Field(discriminator="kind"),
]


class PatchEvalArmSpecModel(StrictBase):
    wire_profile: Literal["LegacyJson", "NativeSympathetic", "TmlNativeBash"] | None = None
    weights: ArmWeightsUnion = Field(default_factory=lambda: ArmWeightsStock(kind="unpatched_stock"))
    description: StrictStr | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"weights": self.weights.to_wire()}
        if self.wire_profile is not None:
            out["wire_profile"] = self.wire_profile
        if self.description is not None:
            out["description"] = str(self.description)
        return out


class PatchEvalPromptItemModel(StrictBase):
    item_id: StrictStr
    habitat: StrictStr = ""
    prompt_wire: StrictStr
    max_new_tokens: StrictInt | None = None
    effort: StrictInt
    sampling: ExoSamplingParamsModel | None = None
    expected_substring: StrictStr | None = None
    expected_any_substrings: list[StrictStr] = Field(default_factory=list)
    forbidden_substring: StrictStr | None = None
    named_token_spans: list[NamedTokenSpanModel] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        spans_wire = [sp.to_wire() for sp in self.named_token_spans]
        max_end = max((sp["end_token"] for sp in spans_wire), default=8)
        _ = capture_runner.resolve_semantic_spans(
            [1] * max(1, max_end), spans_wire, prompt_len=max(1, max_end)
        )
        out: dict[str, Any] = {
            "item_id": str(self.item_id),
            "habitat": str(self.habitat),
            "prompt_wire": str(self.prompt_wire),
            "effort": _parse_and_reemit_effort_milli(self.effort),
        }
        if self.sampling is not None:
            out["sampling"] = self.sampling.to_wire()
        if self.max_new_tokens is not None:
            if self.max_new_tokens < 0:
                raise ValueError("Negative max_new_tokens")
            out["max_new_tokens"] = int(self.max_new_tokens)
        if self.expected_substring is not None:
            out["expected_substring"] = str(self.expected_substring)
        if self.expected_any_substrings:
            out["expected_any_substrings"] = [str(s) for s in self.expected_any_substrings]
        if self.forbidden_substring is not None:
            out["forbidden_substring"] = str(self.forbidden_substring)
        if spans_wire:
            out["named_token_spans"] = spans_wire
        return out


class TargetPromptsModel(StrictBase):
    kind: Literal["prompts"]
    prompts: list[PatchEvalPromptItemModel]

    def to_wire(self) -> dict[str, Any]:
        if not self.prompts:
            raise ValueError("PatchEvalTargetSpec::Prompts.prompts must be non-empty")
        return {
            "kind": "prompts",
            "prompts": [p.to_wire() for p in self.prompts],
        }


class TargetGymTasksModel(StrictBase):
    kind: Literal["gym_tasks"]
    task_ids: list[StrictStr]
    max_turns: StrictInt | None = None

    def to_wire(self) -> dict[str, Any]:
        if not self.task_ids:
            raise ValueError("PatchEvalTargetSpec::GymTasks.task_ids must be non-empty")
        out: dict[str, Any] = {
            "kind": "gym_tasks",
            "task_ids": [str(t) for t in self.task_ids],
        }
        if self.max_turns is not None:
            if self.max_turns < 1:
                raise ValueError("max_turns must be >= 1")
            out["max_turns"] = int(self.max_turns)
        return out


TargetSpecUnion = Annotated[
    Union[TargetPromptsModel, TargetGymTasksModel],
    Field(discriminator="kind"),
]


class PatchEvalSpecManifestModel(StrictBase):
    arms: dict[StrictStr, PatchEvalArmSpecModel]
    tasks_or_prompts: TargetSpecUnion
    seed: StrictInt
    out_dir: StrictStr | None = None
    anchor_kinds: list[StrictStr] = Field(default_factory=list)
    site_steps: list[StrictInt] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        if not self.arms:
            raise ValueError("PatchEvalSpecManifest.arms must be non-empty")
        if not (0 <= self.seed <= 0xFFFF_FFFF_FFFF_FFFF):
            raise ValueError("seed out of u64")
        arms_out: dict[str, Any] = {}
        for arm_name, arm_spec in self.arms.items():
            aw = arm_spec.to_wire()
            mapped_arm = patch_eval._canonical_bundle_arm(arm_name, aw["weights"]["kind"])
            _ = bundle_io.normalize_arm_name(mapped_arm)
            arms_out[str(arm_name)] = aw
        steps_out: list[int] = []
        for s in self.site_steps:
            coord = banks.visit_step_to_coord(int(s), banks.INKLING_2_MINI_3PASS)
            steps_out.append(banks.coord_to_visit_step(coord, banks.INKLING_2_MINI_3PASS))
        out: dict[str, Any] = {
            "arms": arms_out,
            "tasks_or_prompts": self.tasks_or_prompts.to_wire(),
            "seed": int(self.seed),
        }
        if self.out_dir is not None:
            out["out_dir"] = str(self.out_dir)
        if self.anchor_kinds:
            out["anchor_kinds"] = [_validate_hinge_anchor_kind(k) for k in self.anchor_kinds]
        if steps_out:
            out["site_steps"] = steps_out
        return out


def _dispatch_seam(seam: str, payload_json: str) -> Any:
    raw = json.loads(payload_json, object_pairs_hook=_strict_unique_object_pairs)
    if seam == "domain_primitives":
        return DomainPrimitivesEnvelopeModel.model_validate(raw).validate_and_reconstruct()
    if seam == "worker_request":
        return WorkerRequestAdapter.validate_python(raw).to_wire()
    if seam == "worker_response":
        return WorkerResponseAdapter.validate_python(raw).to_wire()
    if seam == "capture_spec_manifest":
        return CaptureSpecManifestModel.model_validate(raw).to_wire()
    if seam == "patch_eval_spec_manifest":
        return PatchEvalSpecManifestModel.model_validate(raw).to_wire()
    if seam == "loop_site_coord":
        return _parse_and_reemit_site(raw, enforce_topology=False)
    if seam == "d1_experiment_arm":
        if not isinstance(raw, str):
            raise ValueError("Expected string arm")
        return bundle_io.normalize_arm_name(raw)
    if seam == "d1_anchor_kind":
        if not isinstance(raw, str):
            raise ValueError("Expected string anchor_kind")
        return bundle_io.normalize_anchor_kind(raw)
    if seam == "named_token_span":
        return NamedTokenSpanModel.model_validate(raw).to_wire()
    if seam == "plain_bpe_tokens":
        if not isinstance(raw, list):
            raise ValueError("Expected list of plain tokens")
        return _validate_plain_bpe_tokens(raw)
    if seam == "patchable_token_id":
        return _validate_patchable_tid(raw)
    if seam == "collar4_splice_spec":
        return Collar4SpliceWireSpecModel.model_validate(raw).to_wire()
    if seam == "exo_branch_spec":
        return ExoIsaBranchSpecModel.model_validate(raw).to_wire()
    if seam == "visit41_deflator_spec":
        return Visit41DeflationWireSpecModel.model_validate(raw).to_wire()
    if seam == "replay_suffix_span":
        return ReplaySuffixSpanModel.model_validate(raw).to_wire()
    if seam == "grammar_spec":
        if not isinstance(raw, dict) or "kind" not in raw:
            raise ValueError("Expected tagged GrammarCartridgeSpec object")
        return TypeAdapter(GrammarSpecUnion).validate_python(raw).to_wire()
    if seam == "tml_effort":
        return _parse_and_reemit_effort_milli(raw)
    if seam == "raw_capture_runner_route_domain":
        mode, ids = capture_runner._resolve_route_score_domain(
            raw, sidecar_banks.INKLING_UNPADDED_VOCAB_SIZE
        )
        return {"mode": mode, "ids": ids}
    if seam == "raw_bundle_io_coerce_arm":
        coerced = bundle_io._coerce_anchor_dict(
            {"anchor_id": 0, "task_id": "t0", "arm": raw}
        )
        return coerced["arm"]
    raise ValueError(f"Unknown seam {seam!r}")


sys.stdout.write(json.dumps({"status": "ready"}) + "\n")
sys.stdout.flush()

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    seam = req["seam"]
    payload_json = req["payload_json"]
    try:
        rebuilt = _dispatch_seam(seam, payload_json)
        resp = {"ok": True, "payload_json": json.dumps(rebuilt, separators=(",", ":"))}
    except Exception as exc:  # noqa: BLE001
        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
    sys.stdout.flush()
"#;

#[derive(Serialize)]
struct CodecPipeRequest<'a> {
    seam: &'a str,
    payload_json: &'a str,
}

#[derive(Deserialize)]
struct CodecPipeResponse {
    ok: bool,
    #[serde(default)]
    payload_json: String,
    #[serde(default)]
    error: String,
}

struct PersistentPythonCodecChild {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl Drop for PersistentPythonCodecChild {
    fn drop(&mut self) {
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors().nth(3)
        .expect("workspace root above crates/runtime/portia-runtime")
        .to_path_buf()
}

fn apply_ld_library_path(cmd: &mut Command) {
    let mut dirs: Vec<String> = Vec::new();
    for env_key in ["PORTIA_EXTRA_LD_LIBRARY_PATH", "NIX_LD_LIBRARY_PATH"] {
        if let Ok(raw) = std::env::var(env_key) {
            for entry in raw.split(':').map(str::trim).filter(|s| !s.is_empty()) {
                if Path::new(entry).is_dir() && !dirs.iter().any(|d| d == entry) {
                    dirs.push(entry.to_string());
                }
            }
        }
    }
    if Path::new("/run/opengl-driver/lib").is_dir()
        && !dirs.iter().any(|d| d == "/run/opengl-driver/lib")
    {
        dirs.push("/run/opengl-driver/lib".to_string());
    }
    if !dirs.is_empty() {
        let prefix = dirs.join(":");
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let combined = if existing.is_empty() {
            prefix
        } else {
            format!("{prefix}:{existing}")
        };
        cmd.env("LD_LIBRARY_PATH", combined);
    }
}

impl PersistentPythonCodecChild {
    fn spawn() -> Self {
        let ws = workspace_root();
        let scripts_dir = ws.join("scripts");
        let worker_anchor = scripts_dir.join("portia_inkling_stdio_worker.py");
        let python_bin = resolve_default_worker_python(Some(&worker_anchor));

        let mut cmd = Command::new(&python_bin);
        cmd.arg("-u")
            .arg("-c")
            .arg(PYTHON_CODEC_DRIVER)
            .arg(&scripts_dir)
            .current_dir(&ws)
            .env("PYTHONPATH", &scripts_dir)
            .env("TRANSFORMERS_NO_TORCHVISION", "1")
            .env("TRANSFORMERS_NO_TF", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        apply_ld_library_path(&mut cmd);

        let mut child = cmd
            .spawn()
            .unwrap_or_else(|e| panic!("failed spawning persistent Python codec ({python_bin}): {e}"));
        let stdin = BufWriter::new(child.stdin.take().expect("child stdin"));
        let mut stdout = BufReader::new(child.stdout.take().expect("child stdout"));

        let mut ready_line = String::new();
        stdout
            .read_line(&mut ready_line)
            .expect("read Python codec ready handshake");
        let ready: serde_json::Value = serde_json::from_str(ready_line.trim()).unwrap_or_else(|e| {
            panic!("invalid Python codec handshake line {ready_line:?}: {e}")
        });
        assert_eq!(
            ready.get("status").and_then(serde_json::Value::as_str),
            Some("ready"),
            "unexpected Python codec handshake: {ready}"
        );

        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn call_seam(&mut self, seam: &str, payload_json: &str) -> Result<String, String> {
        let line = serde_json::to_string(&CodecPipeRequest { seam, payload_json })
            .expect("serialize CodecPipeRequest");
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.write_all(b"\n"))
            .and_then(|()| self.stdin.flush())
            .expect("write line to persistent Python codec");

        let mut resp_line = String::new();
        let n = self
            .stdout
            .read_line(&mut resp_line)
            .expect("read line from persistent Python codec");
        assert!(n > 0, "persistent Python codec exited unexpectedly");

        let resp: CodecPipeResponse =
            serde_json::from_str(resp_line.trim()).expect("deserialize CodecPipeResponse");
        if resp.ok {
            Ok(resp.payload_json)
        } else {
            Err(resp.error)
        }
    }
}

fn warm_python_pipe() -> &'static Mutex<PersistentPythonCodecChild> {
    static PIPE: OnceLock<Mutex<PersistentPythonCodecChild>> = OnceLock::new();
    PIPE.get_or_init(|| Mutex::new(PersistentPythonCodecChild::spawn()))
}

fn python_roundtrip_json(seam: &str, payload_json: &str) -> Result<String, String> {
    let mut guard = warm_python_pipe()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.call_seam(seam, payload_json)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DomainPrimitivesEnvelope {
    coord: LoopSiteCoord,
    bank: CartridgeBank,
    non_base_bank: NonBaseCartridgeBank,
    wire_bank_key: WireBankKey,
    channel: ExoChannel,
    role_envelope: ExoRoleEnvelope,
    role_stance: ExoRoleStance,
    splice_regime: ExoSpliceRegime,
    arm: D1ExperimentArm,
    anchor_kind: D1AnchorKind,
    effort: TmlReasoningEffort,
    patchable_tid: ExoPatchableTokenId,
    plain_tokens: InklingPlainBpeTokens,
    framed_tokens: FramedWireTokens,
    route_domain: RouteScoreDomain,
}

fn arb_pen_owner() -> BoxedStrategy<PenOwner> {
    prop_oneof![
        Just(PenOwner::HarnessPen),
        Just(PenOwner::RouterPen),
        Just(PenOwner::PayloadPen),
    ]
    .boxed()
}

fn arb_relay_phase() -> BoxedStrategy<RelayPhase> {
    prop_oneof![
        Just(RelayPhase::ThinkingBody),
        Just(RelayPhase::PostThinkingPrefill),
        Just(RelayPhase::TurnOpenPrefill),
        Just(RelayPhase::ModeLabel),
        Just(RelayPhase::PostModePrefill),
        Just(RelayPhase::PlanBody),
        Just(RelayPhase::PostPlanPrefill),
        Just(RelayPhase::PayloadBody),
        Just(RelayPhase::TurnComplete),
    ]
    .boxed()
}

fn arb_wire_chunk() -> BoxedStrategy<NormalizedWireChunk> {
    let role_env = (arb_exo_role_envelope(), arb_hostile_tml_string()).prop_map(|(role, body)| {
        NormalizedWireChunk::from_user_prompt_envelope(format!(
            "{}<|content_text|>{body}<|end_message|>",
            role.token_str()
        ))
    });
    let chatml_user = arb_hostile_tml_string().prop_map(|body| {
        NormalizedWireChunk::from_user_prompt_envelope(format!(
            "<|im_start|>user\n{body}<|im_end|>\n"
        ))
    });
    let normalized = (arb_hostile_json_string(), prop::option::of(prop::sample::select(&Mode::ALL)))
        .prop_map(|(raw, mode)| NormalizedWireChunk::normalize(&raw, mode));
    prop_oneof![role_env, chatml_user, normalized].boxed()
}

fn arb_runtime_grammar_spec() -> BoxedStrategy<GrammarCartridgeSpec> {
    let lark = prop_oneof![
        Just(r#"start: "{\"pat\":\"x\"}""#.to_string()),
        Just("start: /[a-z0-9_]+/\n".to_string()),
    ]
    .prop_map(GrammarCartridgeSpec::lark);
    let schema = Just(GrammarCartridgeSpec::JsonSchema(serde_json::json!({
        "type": "object",
        "properties": {"cmd": {"type": "string"}},
        "required": ["cmd"]
    })));
    let literals = (
        arb_hostile_json_string().prop_map(|s| if s.is_empty() { Mode::Probe.as_str().into() } else { s }),
        proptest::collection::vec("[a-zA-Z0-9_]{1,8}", 0..=2),
    )
        .prop_map(|(first, rest)| {
            GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(first, rest))
        });
    prop_oneof![
        Just(GrammarCartridgeSpec::Unconstrained),
        lark,
        schema,
        literals,
    ]
    .boxed()
}

fn arb_replay_suffix_span() -> BoxedStrategy<ReplaySuffixSpan> {
    (
        arb_cartridge_bank(),
        arb_pen_owner(),
        proptest::collection::vec(0u32..INKLING_UNPADDED_VOCAB_SIZE as u32, 0..=6),
    )
        .prop_map(|(bank, pen, token_ids)| ReplaySuffixSpan {
            bank,
            pen,
            token_ids,
        })
        .boxed()
}

fn arb_sha256_hex() -> BoxedStrategy<String> {
    "[0-9a-f]{64}".boxed()
}

fn arb_trimmed_slot() -> BoxedStrategy<String> {
    prop_oneof![
        Just("default".to_string()),
        Just("actor/impl+parser".to_string()),
        Just("job4_spec_tester".to_string()),
        "[a-zA-Z0-9_./+-]{1,20}",
    ]
    .boxed()
}

fn arb_worker_request() -> BoxedStrategy<WorkerRequest> {
    let prefill = (
        arb_cartridge_bank(),
        arb_pen_owner(),
        arb_wire_chunk(),
        proptest::collection::vec(proptest::collection::vec(0u32..199_998, 1..=4), 0..=2),
        any::<bool>(),
        proptest::collection::vec(0usize..24, 0..=3),
        proptest::collection::btree_set(arb_loop_site_coord(), 0..=3)
            .prop_map(|s| s.into_iter().collect::<Vec<_>>()),
        any::<bool>(),
    )
        .prop_map(
            |(
                bank,
                pen,
                text,
                token_batches,
                reset_kv,
                capture_layers,
                capture_sites,
                capture_residual,
            )| WorkerRequest::Prefill {
                bank,
                pen,
                text,
                token_batches,
                reset_kv,
                capture_layers,
                capture_sites,
                capture_residual,
            },
        );

    let sample = (
        arb_cartridge_bank(),
        arb_pen_owner(),
        arb_relay_phase(),
        prop::option::of(proptest::collection::vec(0u32..199_998, 1..=4)),
        prop::option::of(arb_runtime_grammar_spec()),
        prop::option::of(any::<u64>()),
    )
        .prop_map(|(bank, pen, phase, allowed_token_ids, grammar_spec, seed)| {
            let sampler = portia_runtime::ThinkingSampling::GREEDY;
            WorkerRequest::SampleToken {
                thinking_sampling: (phase == RelayPhase::ThinkingBody)
                    .then_some(seed.map_or(sampler, |s| sampler.with_seed(s))),
                bank,
                pen,
                phase,
                allowed_token_ids,
                grammar_spec,
            }
        });

    let consume = (
        arb_cartridge_bank(),
        arb_pen_owner(),
        0u32..200_058,
        proptest::collection::vec(0usize..24, 0..=3),
        proptest::collection::btree_set(arb_loop_site_coord(), 0..=3)
            .prop_map(|s| s.into_iter().collect::<Vec<_>>()),
        any::<bool>(),
    )
        .prop_map(
            |(bank, pen, token_id, capture_layers, capture_sites, capture_residual)| {
                WorkerRequest::ConsumeToken {
                    bank,
                    pen,
                    token_id,
                    capture_layers,
                    capture_sites,
                    capture_residual,
                }
            },
        );

    let gen_span =
        arb_exo_isa_turn_request_spec().prop_map(|spec| WorkerRequest::GenerateSpan { spec });
    let gen_batch = proptest::collection::vec(arb_exo_isa_turn_request_spec(), 1..=3)
        .prop_map(|specs| WorkerRequest::GenerateSpanBatch { specs });
    let gen_sibs = arb_exo_deflated_siblings_request().prop_map(|request| {
        WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Inkling(request),
        }
    });
    let gen_qwen_sibs = (
        proptest::collection::vec(0u32..151_936, 2..=6),
        1usize..=4,
        prop_oneof![
            (Just(QwenDeflationArm::Deflated), (1u32..=8).prop_map(|k| f64::from(k) * 0.25)),
            (Just(QwenDeflationArm::Random), Just(0.0)),
            (Just(QwenDeflationArm::ShamDeflate), Just(1.0)),
        ],
        arb_sha256_hex(),
    )
        .prop_map(|(prompt_token_ids, k_siblings, (arm, gamma), sha)| {
            WorkerRequest::GenerateDeflatedSiblings {
                request: DeflatedSiblingsWireRequest::Qwen(QwenDeflatedSiblingsRequest {
                    qwen_turn: QwenSiblingTurnSpec {
                        prompt_token_ids,
                        prefix_kv_slot: Some(KvSlotId::new("sql_prefix_snap")),
                        prefix_spans: vec![QwenPrefixSpanSpec {
                            bank: CartridgeBank::OrientTrunk,
                            token_ids: vec![7, 8],
                        }],
                        persist_lane_kv_slots: (0..k_siblings)
                            .map(|idx| Some(format!("sql_lane_{idx}")))
                            .collect(),
                        phase: Some(RelayPhase::ThinkingBody),
                        grammar_spec: None,
                        pin_subspace: Some(QwenPinSubspaceSpec::SqlUserPrompt { max_rank: Some(4) }),
                        max_new_tokens: 16,
                        temperature: 0.5,
                        top_p: 1.0,
                        min_p: 0.0,
                        seed: 7,
                        stop_token_ids: vec![151_645, 151_643],
                        bank: CartridgeBank::Base,
                        kv_slot: Some(KvSlotId::new("qwen_root")),
                        capture_layers: vec![12],
                        capture_residual: false,
                        record_post_eos_final_forward: false,
                        sidecar_safetensors_out: None,
                        emit_sidecar_blob: false,
                    },
                    k_siblings,
                    include_unperturbed_reference: false,
                    arm,
                    gamma,
                    intervention_site: QwenInterventionSiteSpec {
                        layer: 12,
                        stem_lo: 0,
                        stem_hi: 8,
                        hook_point: LayerHookPoint::PreMlpNormalized,
                    },
                    whitener_ref: Some(WhitenerArtifactRef {
                        safetensors_path: Some(PathBuf::from("whitener.safetensors")),
                        sha256: sha,
                        blob_sha256: None,
                        canonical_model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
                        fit_split_id: None,
                        rank_cutoff_tau: None,
                    }),
                    basis_safetensors_out: None,
                    emit_basis_blob: false,
                }),
            }
        });
    let gen_raw = (proptest::collection::vec(0u32..151_936, 1..=5), prop::option::of(Just(RelayPhase::ThinkingBody)))
        .prop_map(|(prompt_token_ids, phase)| {
        WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                phase,
                slot_id: None,
                prompt_token_ids,
                prefix_slot_id: None,
                append_token_ids: Vec::new(),
                max_new_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: Some(11),
                stop_token_ids: vec![151_645],
                bank: CartridgeBank::Base,
                register_mux: None,
                kv_persistence: Default::default(),
                tensor_vm_bundle_dir: None,
            },
        }
    });
    let gen_raw_batch = proptest::collection::vec(
        proptest::collection::vec(0u32..151_936, 1..=4),
        1..=3,
    )
    .prop_map(|prompts_token_ids| WorkerRequest::GenerateRawTokensBatch {
        request: GenerateRawTokensBatchRequest {
            prompts_token_ids: Some(prompts_token_ids),
            prompts_text: None,
            max_new_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(11),
            stop_token_ids: vec![11],
            stop_text_delimiters: vec!["\n\n".to_owned()],
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        },
    });
    let inspect_bf16 = proptest::collection::vec(0u32..151_936, 1..=4).prop_map(|token_ids| {
        WorkerRequest::InspectBf16Forward {
            request: InspectBf16ForwardRequest {
                token_ids,
                inspect_layers: vec![0, 12],
                bank: CartridgeBank::Base,
                restore_layer_inputs: LayerMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: None,
                return_layer_inputs_inline: false,
                top_k_logits: 8,
            },
        }
    });
    let verify_causal_swap = proptest::collection::vec(1u32..151_936, 2..=4).prop_map(|prefix_a_ids| {
        WorkerRequest::VerifyCausalForkSwap {
            request: VerifyCausalForkSwapRequest {
                layer_idx: 12,
                prefix_b_ids: prefix_a_ids.clone(),
                same_as_a_donor_ids: prefix_a_ids.clone(),
                same_as_b_donor_ids: prefix_a_ids.clone(),
                prefix_a_ids,
                action_a_token_ids: vec![10, 20],
                action_b_token_ids: vec![30, 40],
                action_window_len: 1,
                filler_window_positions_a: Some(vec![0]),
                filler_window_positions_b: Some(vec![0]),
                max_continuation_tokens: 8,
                stop_token_ids: vec![151_645],
                temperature: 0.0,
                seed: Some(42),
                alpha: 1.0,
                bank: CartridgeBank::Base,
                donor_bank: Some(CartridgeBank::OrientTrunk),
            },
        }
    });

    let replay = (
        arb_trimmed_slot().prop_map(SnapshotId::new),
        0usize..=1_024,
        prop::option::of(arb_sha256_hex()),
        proptest::collection::vec(arb_replay_suffix_span(), 0..=3),
        prop::option::of(arb_trimmed_slot().prop_map(SnapshotId::new)),
    )
        .prop_map(
            |(
                snapshot_id,
                prefix_unchanged_tokens,
                expected_prefix_sha256,
                suffix_spans,
                save_post_replay_snapshot,
            )| {
                WorkerRequest::ReplayFromSnapshot {
                    snapshot_id,
                    prefix_unchanged_tokens,
                    expected_prefix_sha256,
                    suffix_spans,
                    save_post_replay_snapshot,
                }
            },
        );

    let splice = (
        arb_collar4_splice_wire_spec(),
        proptest::collection::vec(arb_replay_suffix_span(), 0..=3),
        prop::option::of(arb_trimmed_slot().prop_map(SnapshotId::new)),
    )
        .prop_map(
            |(splice, replacement_spans, save_post_splice_snapshot)| WorkerRequest::SpliceKvSlot {
                splice,
                replacement_spans,
                save_post_splice_snapshot,
            },
        );

    let visit48 = (
        prop::option::of("[a-zA-Z0-9._/-]{3,24}".prop_map(PathBuf::from)),
        any::<bool>(),
        proptest::collection::btree_set(0usize..48, 0..=6)
            .prop_map(|s| s.into_iter().map(VisitStepIndex).collect::<Vec<_>>()),
        proptest::collection::vec(arb_replay_suffix_span(), 0..=2),
        0usize..=32,
    )
        .prop_map(
            |(output_safetensors_path, emit_output_blob, site_steps, spans, top_k_coda_logits)| {
                WorkerRequest::CaptureVisit48Sidecar {
                    output_safetensors_path,
                    emit_output_blob,
                    site_steps,
                    spans,
                    top_k_coda_logits,
                }
            },
        );

    let reload_path = proptest::option::of(arb_sha256_hex()).prop_map(|digest| {
        WorkerRequest::ReloadCartridge {
            request: portia_core::relay::protocol::ReloadCartridgeRequest {
                cartridge_path: digest.as_ref().map(std::path::PathBuf::from),
                expected_sha256: digest,
                expected_recurrent_shutter_sha256: None,
            },
        }
    });
    let reload = prop::option::of(arb_sha256_hex()).prop_map(|cartridge_blob_sha256| {
        WorkerRequest::ReloadCartridgeBundle {
            cartridge_blob_sha256,
        }
    });

    let clone_plain = (arb_trimmed_slot(), arb_trimmed_slot()).prop_map(
        |(src_kv_slot, dst_kv_slot)| WorkerRequest::CloneKvSlot {
            src_kv_slot,
            dst_kv_slot,
            dst_role_bank: None,
            reprefill_spans: Vec::new(),
        },
    );

    let clone_with_role = (
        arb_trimmed_slot(),
        arb_trimmed_slot(),
        arb_exo_role_stance().prop_map(|s| Some(CartridgeBank::ExoRole(s))),
        proptest::collection::vec(arb_replay_suffix_span(), 1..=3),
    )
        .prop_map(
            |(src_kv_slot, dst_kv_slot, dst_role_bank, reprefill_spans)| {
                WorkerRequest::CloneKvSlot {
                    src_kv_slot,
                    dst_kv_slot,
                    dst_role_bank,
                    reprefill_spans,
                }
            },
        );

    let drop_slot = arb_trimmed_slot().prop_map(|kv_slot| WorkerRequest::DropKvSlot { kv_slot });
    let drop_pfx =
        arb_trimmed_slot().prop_map(|prefix| WorkerRequest::DropKvSlotsPrefix { prefix });
    let page = proptest::collection::vec(arb_trimmed_slot().prop_map(KvSlotId::new), 0..=4)
        .prop_map(|active_kv_slots| WorkerRequest::PageInactiveSlots { active_kv_slots });

    let replay_deflated = (
        proptest::collection::vec(arb_replay_suffix_span(), 1..=3),
        prop_oneof![
            Just(InklingDiscoveryArm::Deflated),
            Just(InklingDiscoveryArm::Random),
            Just(InklingDiscoveryArm::ShamDeflate),
        ],
        0usize..=4,
        any::<u64>(),
        proptest::collection::vec(proptest::collection::vec(arb_clean_f32(), 4..=4), 0..=2),
        prop::option::of(arb_trimmed_slot().prop_map(SnapshotId::new)),
    )
        .prop_map(
            |(spans, arm, lane_index, effective_seed, lane_basis_vectors, save_post_turn_snapshot)| {
                let lane_basis_sha256 = compute_lane_basis_sha256(&lane_basis_vectors);
                let gamma = if arm.allows_zero_gamma() { 0.0 } else { 1.0 };
                WorkerRequest::ReplayDeflatedTurn {
                    spans,
                    intervention: ExoDeflatedTurnInterventionSpec {
                        arm,
                        lane_index,
                        effective_seed,
                        gamma,
                        active_token_windows: vec![(2, 6)],
                        lane_basis_vectors,
                        lane_basis_sha256,
                        whitener_spec: None,
                    },
                    save_post_turn_snapshot,
                }
            },
        );

    prop_oneof![
        any::<bool>().prop_map(|include_installed_substrate| WorkerRequest::RuntimeMetadata { include_installed_substrate }),
        (0usize..12_000_000).prop_map(|offset| WorkerRequest::EffectiveTokenizerChunk { offset }),
        Just(WorkerRequest::ResetSession),
        Just(WorkerRequest::ResetTaskState),
        prefill,
        sample,
        consume,
        gen_span,
        gen_batch,
        gen_sibs,
        gen_qwen_sibs,
        gen_raw,
        gen_raw_batch,
        inspect_bf16,
        verify_causal_swap,
        replay,
        replay_deflated,
        splice,
        visit48,
        reload,
        reload_path,
        clone_plain,
        clone_with_role,
        drop_slot,
        drop_pfx,
        page,
    ]
    .boxed()
}

fn arb_clean_f32() -> BoxedStrategy<f32> {
    (-1_024i32..=1_024i32)
        .prop_map(|k| {
            let v = (k as f32) / 128.0;
            if v == 0.0 { 0.0 } else { v }
        })
        .boxed()
}

fn arb_captured_state() -> BoxedStrategy<CapturedLayerState> {
    (
        proptest::collection::vec(arb_clean_f32().prop_map(f64::from), 1..=4),
        prop::option::of(proptest::collection::vec(
            arb_clean_f32().prop_map(f64::from),
            1..=4,
        )),
    )
        .prop_map(|(pre_mlp, residual)| CapturedLayerState { pre_mlp, residual })
        .boxed()
}

fn arb_layer_map() -> BoxedStrategy<LayerMap<CapturedLayerState>> {
    proptest::collection::btree_map((0usize..24).prop_map(LayerIndex), arb_captured_state(), 0..=3)
        .boxed()
}

fn arb_site_map() -> BoxedStrategy<SiteMap<CapturedLayerState>> {
    proptest::collection::btree_map(arb_loop_site_coord(), arb_captured_state(), 0..=3).boxed()
}

fn arb_runtime_provenance() -> BoxedStrategy<RuntimeProvenance> {
    let compat = prop::option::of(
        (
            Just("thinkingmachines/Inkling-2-Mini".to_string()),
            arb_sha256_hex(),
            arb_sha256_hex(),
            prop_oneof![
                Just(ComputeDtype::Bfloat16),
                Just(ComputeDtype::Float16),
                Just(ComputeDtype::Float32),
            ],
            prop::option::of(arb_sha256_hex()),
        )
            .prop_map(|(fam, cfg_sha, tok_sha, dt, git_sha)| {
                Box::new(
                    CheckpointCompatibilityKey::new(fam, &cfg_sha, &tok_sha, dt, git_sha)
                        .expect("valid CheckpointCompatibilityKey"),
                )
            }),
    );

    let measured_digests = (arb_sha256_hex(), arb_sha256_hex(), prop::option::of(arb_sha256_hex()));
    let hello = prop::option::of(measured_digests.prop_map(
        |(cfg_sha, tok_sha, resident_pin_sha256)| MeasuredWorkerHello {
            canonical_model_family: "Qwen/Qwen3-0.6B-Base".to_string(),
            config_sha256: cfg_sha,
            tokenizer_sha256: tok_sha,
            compute_dtype: ComputeDtype::Bfloat16,
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            rms_norm_eps: 1e-6,
            query_layout: QueryLayout::Plain,
            tie_word_embeddings: true,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            recurrent_shutter_sha256: resident_pin_sha256.as_ref().map(|_| "e".repeat(64)),
            resident_pin_sha256,
            mounted_banks_sha256: None,
            eos_token_ids: vec![151_645, 151_643],
            capabilities: BTreeSet::new(),
        },
    ));

    (
        (
            arb_trimmed_slot(),
            prop::option::of(Just(portia_core::ModelFamily::Inkling2Mini)),
            prop::option::of(Just(portia_core::ModelFamily::Inkling2Mini)),
            prop::option::of(arb_sha256_hex()),
            prop::option::of("[a-zA-Z0-9._/-]{4,24}"),
            any::<bool>(),
            any::<bool>(),
        ),
        (
            any::<bool>(),
            prop::option::of("[0-9a-f]{40}"),
            prop::option::of(arb_sha256_hex()),
            prop::option::of("[a-zA-Z0-9._/-]{4,24}"),
            prop::option::of(Just("cpu".to_string())),
            prop::option::of(Just("torch.bfloat16".to_string())),
            prop::option::of(arb_sha256_hex()),
            compat,
            hello,
        ),
    )
        .prop_map(
            |(
                (
                    requested_model,
                    resolved_model_family,
                    cartridge_model_family,
                    cartridge_sha256,
                    cartridge_path,
                    model_mismatch_override,
                    cartridge_mounted,
                ),
                (
                    actual_model_loaded,
                    checkpoint_revision,
                    effective_tokenizer_sha256,
                    resolved_model_path,
                    device,
                    dtype,
                    numerical_backend_sha256,
                    compatibility_key,
                    measured_hello,
                ),
            )| RuntimeProvenance {
                bank_release: None,
                qwen_thinking_tokens: effective_tokenizer_sha256.as_ref().map(|_| portia_core::bpe::QwenThinkingTokens::QWEN35),
                requested_model,
                resolved_model_family,
                cartridge_model_family,
                cartridge_sha256,
                cartridge_path,
                model_mismatch_override,
                cartridge_mounted,
                actual_model_loaded,
                checkpoint_revision,
                effective_tokenizer_sha256,
                resolved_model_path,
                device,
                dtype,
                numerical_backend_sha256,
                compatibility_key,
                measured_hello,
            },
        )
        .boxed()
}

fn arb_worker_response() -> BoxedStrategy<WorkerResponse> {
    let runtime_meta = (
        arb_runtime_provenance(),
        proptest::collection::btree_set(
            arb_non_base_cartridge_bank().prop_map(CartridgeBank::from),
            0..=5,
        ),
        any::<bool>(),
        proptest::option::of(1u32..1_000_000),
        proptest::option::of(1usize..256),
        proptest::option::of(any::<u64>()),
    )
        .prop_map(
            |(provenance, available_banks, executable_ready, worker_pid, frontier_max_batch_size, mount_epoch)| {
                WorkerResponse::RuntimeMetadata {
                    provenance,
                    available_banks,
                    executable_ready,
                    installed_substrate: None,
                    worker_pid,
                    mount_epoch,
                    frontier_max_batch_size,
                }
            },
        );

    let prefilled = (
        proptest::collection::vec(0u32..200_058, 0..=6),
        arb_layer_map(),
        arb_site_map(),
        proptest::collection::vec(0u32..200_058, 0..=3),
    )
        .prop_map(
            |(token_ids, captured_layers, captured_sites, top_token_ids)| {
                WorkerResponse::Prefilled {
                    token_ids,
                    captured_layers,
                    captured_sites,
                    top_token_ids,
                }
            },
        );

    let sampled = (
        0u32..200_058,
        arb_hostile_tml_string(),
        proptest::collection::vec(0u32..200_058, 0..=3),
        proptest::collection::vec(0u32..200_058, 0..=3),
    )
        .prop_map(|(token_id, token_piece, token_ids, top_token_ids)| {
            WorkerResponse::SampledToken {
                token_id,
                token_piece,
                token_ids,
                top_token_ids,
            }
        });

    let consumed = (
        proptest::collection::vec(0u32..200_058, 0..=3),
        arb_layer_map(),
        arb_site_map(),
        proptest::collection::vec(0u32..200_058, 0..=3),
    )
        .prop_map(
            |(token_ids, captured_layers, captured_sites, top_token_ids)| {
                WorkerResponse::ConsumedToken {
                    token_ids,
                    captured_layers,
                    captured_sites,
                    top_token_ids,
                }
            },
        );

    let gen_span =
        arb_exo_isa_turn_output().prop_map(|output| WorkerResponse::GeneratedSpan { output });
    let gen_batch = proptest::collection::vec(arb_exo_isa_turn_output(), 1..=3)
        .prop_map(|outputs| WorkerResponse::GeneratedSpanBatch { outputs });
    let budget_abort = (
        prop_oneof![
            Just(portia_core::exo::ExoThinkingPhase::ThinkingBody),
            Just(portia_core::exo::ExoThinkingPhase::PlanBody),
        ],
        0usize..=16_384,
    );
    let aborted = (budget_abort.clone(), prop::option::of(arb_trimmed_slot())).prop_map(
        |((phase, budget), slot_id)| WorkerResponse::ThinkingBudgetAborted {
            phase,
            budget,
            slot_id,
        },
    );
    let gen_batch_partial = (
        arb_trimmed_slot(),
        arb_exo_isa_turn_output(),
        arb_trimmed_slot(),
        arb_hostile_tml_string(),
        budget_abort,
        arb_trimmed_slot(),
    )
        .prop_map(|(s0, out0, s1, err1, (phase, budget), slot_id)| WorkerResponse::GeneratedSpanBatchPartial {
            outcomes: vec![
                SpanBatchMemberOutcome::Committed {
                    slot_id: s0,
                    output: Box::new(out0),
                },
                SpanBatchMemberOutcome::Failed {
                    slot_id: s1,
                    error: err1,
                },
                SpanBatchMemberOutcome::ThinkingBudgetAborted {
                    slot_id,
                    phase,
                    budget,
                },
            ],
        });
    let replayed_deflated = (0usize..=640)
        .prop_map(|seq_len_after| WorkerResponse::ReplayedDeflatedTurn { seq_len_after });
    let gen_sibs = arb_exo_deflated_siblings_reply().prop_map(|reply| {
        WorkerResponse::GeneratedDeflatedSiblings {
            reply: DeflatedSiblingsWireReply::Inkling(reply),
        }
    });
    let gen_qwen_sibs = (
        proptest::collection::vec(1u32..151_600, 2..=5),
        proptest::collection::vec(1u32..151_600, 2..=5),
    )
        .prop_map(|(toks_a, toks_b)| {
            let verdict = if toks_a == toks_b {
                SiblingPairVerdictKind::IdenticalNoDivergence
            } else {
                SiblingPairVerdictKind::Diverged
            };
            let p = QwenPairwiseCursorRecord {
                lane_a: 0,
                lane_b: 1,
                k_div: (toks_a != toks_b).then_some(0),
                verdict,
                pre_divergence_cursor: None,
                post_divergence_span: None,
                post_divergence_span_b: None,
            };
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Qwen(QwenDeflatedSiblingsReply {
                    qwen_siblings: vec![
                        QwenSiblingLaneOutput {
                            lane_index: 0,
                            is_unperturbed_reference: false,
                            emitted_token_ids: toks_a,
                            text: "a".to_string(),
                            stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
                            stem_token_count: 2,
                            persisted_kv_slot: Some("sql_lane_0".to_string()),
                        },
                        QwenSiblingLaneOutput {
                            lane_index: 1,
                            is_unperturbed_reference: false,
                            emitted_token_ids: toks_b,
                            text: "b".to_string(),
                            stop_reason: GenerationStopReason::LengthCapCensored,
                            stem_token_count: 2,
                            persisted_kv_slot: None,
                        },
                    ],
                    rank_valid_mask: vec![true, false],
                    pairwise_cursors: vec![p],
                    basis_rank: 1,
                    shared_prefix_seq_len: 5,
                    max_pairwise_whitened_abs_cos: 0.25,
                    pin_subspace_rank: Some(2),
                    pin_token_indices: vec![1, 2],
                    max_pin_basis_abs_cos: Some(0.0),
                    persisted_kv_slots: vec![Some("sql_lane_0".to_string()), None],
                    basis_safetensors_path: None,
                    basis_sha256: None,
                    basis_blob_sha256: None,
                    sidecar_safetensors_path: None,
                    sidecar_sha256: None,
                    sidecar_blob_sha256: None,
                }),
            }
        });
    let gen_raw_resp = proptest::collection::vec(1u32..151_600, 1..=5).prop_map(|toks| {
        WorkerResponse::GeneratedRawTokens {
            reply: GenerateRawTokensReply {
                emitted_token_ids: toks,
                text: "raw".to_string(),
                stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
                seq_len_after: 12,
                final_mux_state: None,
                tensor_vm_any_active: None,
            },
        }
    });
    let gen_raw_batch_resp = proptest::collection::vec(1u32..151_600, 1..=4).prop_map(|toks| {
        WorkerResponse::GeneratedRawTokensBatch {
            reply: GenerateRawTokensBatchReply {
                items: vec![GenerateRawTokensReply {
                    emitted_token_ids: toks,
                    text: "batch".to_string(),
                    stop_reason: GenerationStopReason::StopDelimiter,
                    seq_len_after: 8,
                    final_mux_state: None,
                    tensor_vm_any_active: None,
                }],
            },
        }
    });
    let inspected_bf16_resp = arb_sha256_hex().prop_map(|sha| {
        let mut layers = LayerMap::new();
        layers.insert(
            LayerIndex(12),
            Bf16LayerForwardInspection {
                gate_max: 2.5,
                gate_min: -8.0,
                up_l2: 1.25,
                down_write_l2: 0.5,
                exact_zero_fraction: 0.75,
                signed_neg_zero_fraction: Some(0.5),
                appended_slot_gate_max: Some(-8.0),
                appended_slot_down_write_l2: Some(0.0),
                layer_inputs_f32: Vec::new(),
            },
        );
        WorkerResponse::InspectedBf16Forward {
            reply: InspectBf16ForwardReply {
                layers,
                next_token_top_logits: vec![TopTokenLogit {
                    token_id: 42,
                    logit: 12.5,
                }],
                full_logits_sha256: sha,
                full_logits_linf: 12.5,
                argmax_token_id: 42,
                compute_dtype: None,
                native_bf16_supported: None,
            },
        }
    });
    let causal_swap_resp = any::<bool>().prop_map(|is_verified_causal_fork| {
        let mut arms = std::collections::BTreeMap::new();
        arms.insert(
            "stock".to_string(),
            CausalSwapArmWireResult {
                arm_name: "stock".to_string(),
                next_action_margin: 2.5,
                margin_shift_vs_stock: 0.0,
                next_action_argmax_id: 10,
                perturbation_l2_norm: 0.0,
                emitted_token_ids: vec![10, 20],
                stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
                forced_first_action_tail_ids: vec![20],
                forced_tail_matches_stock: true,
            },
        );
        let mk_dir = |label: &str| DirectionalDonorSwapWireSummary {
            direction_label: label.to_string(),
            layer_idx: 12,
            action_window_positions: vec![3],
            filler_window_positions: vec![0],
            stock_state_repeatable_max_abs_diff: 0.0,
            arms: arms.clone(),
            causal_selectivity_passed: is_verified_causal_fork,
        };
        WorkerResponse::CausalForkSwapVerified {
            reply: VerifyCausalForkSwapReply {
                layer_idx: 12,
                is_verified_causal_fork,
                a_from_b: mk_dir("recipient_A_from_donor_B"),
                b_from_a: mk_dir("recipient_B_from_donor_A"),
            },
        }
    });

    let replayed = (
        arb_trimmed_slot().prop_map(SnapshotId::new),
        0usize..=512,
        0usize..=128,
        0usize..=640,
    )
        .prop_map(
            |(snapshot_id, prefix_unchanged_tokens, replayed_suffix_tokens, seq_len_after)| {
                WorkerResponse::ReplayedFromSnapshot {
                    snapshot_id,
                    prefix_unchanged_tokens,
                    replayed_suffix_tokens,
                    seq_len_after,
                }
            },
        );

    let spliced = (
        arb_exo_splice_regime(),
        0usize..=512,
        0usize..=640,
        0usize..=640,
        0usize..=16,
        0usize..=512,
        0usize..=640,
    )
        .prop_map(
            |(
                regime,
                prefix_unchanged_tokens,
                old_suffix_start_token,
                new_suffix_start_token,
                collar_recompute_tokens,
                tokens_saved,
                seq_len_after,
            )| WorkerResponse::KvSlotSpliced {
                receipt: ExoSpliceReceipt {
                    regime,
                    prefix_unchanged_tokens,
                    old_suffix_start_token,
                    new_suffix_start_token,
                    collar_recompute_tokens,
                    tokens_saved,
                },
                seq_len_after,
            },
        );

    let visit48 = (
        prop_oneof![
            Just(PathBuf::new()),
            "[a-zA-Z0-9._/-]{4,24}".prop_map(PathBuf::from),
        ],
        prop::option::of(arb_sha256_hex()),
        Just("portia-inkling-visit48-v1".to_string()),
        1usize..=128,
        1usize..=48,
        arb_sha256_hex(),
    )
        .prop_map(
            |(
                output_safetensors_path,
                output_blob_sha256,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            )| WorkerResponse::CapturedVisit48Sidecar {
                output_safetensors_path,
                output_blob_sha256,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            },
        );

    let cloned = (
        arb_trimmed_slot(),
        arb_trimmed_slot(),
        any::<bool>(),
        any::<bool>(),
        0usize..=512,
        proptest::option::of(arb_sha256_hex()),
    )
        .prop_map(
            |(src_kv_slot, dst_kv_slot, existed, reprefilled, seq_len, prefix_sha256)| {
                WorkerResponse::KvSlotCloned {
                    src_kv_slot,
                    dst_kv_slot,
                    existed,
                    reprefilled,
                    seq_len,
                    prefix_sha256,
                }
            },
        );

    let dropped = (arb_trimmed_slot(), any::<bool>())
        .prop_map(|(kv_slot, existed)| WorkerResponse::KvSlotDropped { kv_slot, existed });
    let dropped_many = proptest::collection::vec(arb_trimmed_slot(), 0..=4)
        .prop_map(|dropped_slots| WorkerResponse::DroppedKvSlots { dropped_slots });
    let paged = (
        proptest::collection::vec(arb_trimmed_slot().prop_map(KvSlotId::new), 0..=3),
        proptest::collection::vec(arb_trimmed_slot().prop_map(KvSlotId::new), 0..=3),
    )
        .prop_map(|(paged_to_cpu_slots, resident_gpu_slots)| {
            WorkerResponse::InactiveSlotsPaged {
                paged_to_cpu_slots,
                resident_gpu_slots,
            }
        });
    let error_kind = proptest::option::of(prop_oneof![
        Just(portia_runtime::WorkerErrorKind::RequestError),
        Just(portia_runtime::WorkerErrorKind::StaleMountEpoch),
        Just(portia_runtime::WorkerErrorKind::SlotPoisoned),
        Just(portia_runtime::WorkerErrorKind::WorkerPoisoned),
        Just(portia_runtime::WorkerErrorKind::Other),
    ]);
    let err = (arb_hostile_tml_string(), error_kind)
        .prop_map(|(message, error_kind)| WorkerResponse::Error { message, error_kind });
    let unk = arb_trimmed_slot().prop_map(|op| WorkerResponse::UnknownOp { op });

    prop_oneof![
        runtime_meta,
        proptest::collection::vec(any::<u8>(), 1..120).prop_map(|bytes| WorkerResponse::EffectiveTokenizerChunk {
            total_bytes: bytes.len(), hex: hex::encode(bytes),
        }),
        prefilled,
        sampled,
        consumed,
        gen_span,
        gen_batch,
        gen_batch_partial,
        aborted,
        gen_sibs,
        gen_qwen_sibs,
        gen_raw_resp,
        gen_raw_batch_resp,
        inspected_bf16_resp,
        causal_swap_resp,
        replayed,
        replayed_deflated,
        spliced,
        visit48,
        cloned,
        dropped,
        dropped_many,
        paged,
        err,
        unk,
    ]
    .boxed()
}

#[derive(Debug, Clone)]
enum NegativeWireCase {
    RedundantZeroVisit(String),
    LeadingZeroOrInvalidCoord(String),
    UnknownFieldCaptureManifest(CaptureSpecManifest, String),
    UnknownFieldPatchEvalManifest(PatchEvalSpecManifest, String),
    UnknownFieldCollarSplice(Collar4SpliceWireSpec, String),
    UnknownFieldExoBranch(ExoIsaBranchSpec, String),
    UnknownFieldDeflator(Visit41DeflationWireSpec, String),
    UnknownFieldReplaySpan(ReplaySuffixSpan, String),
    InvalidExperimentArm(String),
    InvalidAnchorKind(String),
    InvertedNamedTokenSpan {
        span_kind: String,
        start_token: usize,
        end_token: usize,
    },
    OutOfBoundsPlainBpeTokens(Vec<u32>),
    InvalidPatchableTokenId(u32),
    EmptyLiteralSetGrammar,
    OutOfRangeMilliEffort(u32),
}

fn inject_extra_field(mut val: serde_json::Value, key: &str) -> String {
    if let Some(obj) = val.as_object_mut() {
        obj.insert(key.to_string(), serde_json::json!(1));
    }
    serde_json::to_string(&val).expect("serialize mutated json")
}

fn arb_negative_wire_case() -> BoxedStrategy<NegativeWireCase> {
    let redundant_zero = (0usize..1024)
        .prop_map(|l| NegativeWireCase::RedundantZeroVisit(format!("{l}@0")));
    let bad_coord = prop_oneof![
        (0usize..100).prop_map(|l| format!("0{l}")),
        (0usize..24, 1usize..9).prop_map(|(l, v)| format!("{l}@0{v}")),
        Just(String::new()),
        Just("-1".to_string()),
        Just("1024".to_string()),
        Just("17@64".to_string()),
        Just("17@1@2".to_string()),
    ]
    .prop_map(NegativeWireCase::LeadingZeroOrInvalidCoord);

    let extra_key = prop_oneof![
        Just("bogus_extra_field".to_string()),
        "[a-z]{4,10}_unexpected".prop_map(String::from),
    ];

    let unk_cap = (arb_capture_spec_manifest(), extra_key.clone())
        .prop_map(|(m, k)| NegativeWireCase::UnknownFieldCaptureManifest(m, k));
    let unk_eval = (arb_patch_eval_spec_manifest(), extra_key.clone())
        .prop_map(|(m, k)| NegativeWireCase::UnknownFieldPatchEvalManifest(m, k));
    let unk_splice = (arb_collar4_splice_wire_spec(), extra_key.clone())
        .prop_map(|(s, k)| NegativeWireCase::UnknownFieldCollarSplice(s, k));
    let unk_branch = (
        arb_exo_isa_turn_request_spec().prop_map(|s| s.branches[0].clone()),
        extra_key.clone(),
    )
        .prop_map(|(b, k)| NegativeWireCase::UnknownFieldExoBranch(b, k));
    let unk_def = (
        Just(Visit41DeflationWireSpec::default()),
        extra_key.clone(),
    )
        .prop_map(|(d, k)| NegativeWireCase::UnknownFieldDeflator(d, k));
    let unk_span = (arb_replay_suffix_span(), extra_key)
        .prop_map(|(sp, k)| NegativeWireCase::UnknownFieldReplaySpan(sp, k));

    let bad_arm = prop_oneof![
        Just("baseline".to_string()),
        Just("control".to_string()),
        Just("v2".to_string()),
        Just(String::new()),
    ]
    .prop_map(NegativeWireCase::InvalidExperimentArm);

    let bad_anchor = prop_oneof![
        Just("eof".to_string()),
        Just("bos".to_string()),
        Just("unknown_hinge".to_string()),
        Just(String::new()),
    ]
    .prop_map(NegativeWireCase::InvalidAnchorKind);

    let inv_span = (arb_trimmed_slot(), 0usize..=512, 1usize..=256).prop_map(
        |(span_kind, end_token, delta)| NegativeWireCase::InvertedNamedTokenSpan {
            span_kind,
            start_token: end_token + delta,
            end_token,
        },
    );

    let bad_plain = (
        proptest::collection::vec(0u32..INKLING_NATURAL_VOCAB_LIMIT, 0..=4),
        prop_oneof![
            Just(INKLING_NATURAL_VOCAB_LIMIT),
            Just(200_000),
            Just(200_010),
            Just(TOK_IMAGE_PLACEHOLDER),
            INKLING_NATURAL_VOCAB_LIMIT..=201_024,
        ],
    )
        .prop_map(|(mut prefix, bad)| {
            prefix.push(bad);
            NegativeWireCase::OutOfBoundsPlainBpeTokens(prefix)
        });

    let bad_patch_tid = prop_oneof![
        Just(TOK_IMAGE_PLACEHOLDER),
        Just(INKLING_UNPADDED_VOCAB_SIZE as u32),
        (INKLING_UNPADDED_VOCAB_SIZE as u32)..=210_000u32,
    ]
    .prop_map(NegativeWireCase::InvalidPatchableTokenId);

    let bad_effort = (1_000u32..=65_535u32).prop_map(NegativeWireCase::OutOfRangeMilliEffort);

    prop_oneof![
        redundant_zero,
        bad_coord,
        unk_cap,
        unk_eval,
        unk_splice,
        unk_branch,
        unk_def,
        unk_span,
        bad_arm,
        bad_anchor,
        inv_span,
        bad_plain,
        bad_patch_tid,
        Just(NegativeWireCase::EmptyLiteralSetGrammar),
        bad_effort,
    ]
    .boxed()
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 160,
        failure_persistence: None,
        .. ProptestConfig::default()
    })]

    // ── Property 1: Domain Coordinate, Bank, ISA, Effort, & D1 Taxonomy Bijection ───────────────
    #[test]
    fn prop_1_domain_coordinate_bank_and_isa_bijection_over_warm_python_pipe(
        coord in arb_loop_site_coord(),
        bank in arb_cartridge_bank(),
        non_base_bank in arb_non_base_cartridge_bank(),
        wire_bank_key in arb_wire_bank_key(),
        channel in arb_exo_channel(),
        role_envelope in arb_exo_role_envelope(),
        role_stance in arb_exo_role_stance(),
        splice_regime in arb_exo_splice_regime(),
        arm in arb_d1_experiment_arm(),
        anchor_kind in arb_d1_anchor_kind(),
        effort in arb_tml_reasoning_effort(),
        patchable_tid in arb_exo_patchable_token_id(),
        plain_tokens in arb_plain_bpe_tokens(),
        framed_tokens in arb_framed_wire_tokens(),
        route_domain in arb_route_score_domain(),
    ) {
        let original = DomainPrimitivesEnvelope {
            coord,
            bank,
            non_base_bank,
            wire_bank_key,
            channel,
            role_envelope,
            role_stance,
            splice_regime,
            arm,
            anchor_kind,
            effort,
            patchable_tid,
            plain_tokens,
            framed_tokens,
            route_domain,
        };
        let rust_wire = serde_json::to_string(&original).expect("serialize DomainPrimitivesEnvelope");
        let py_wire = python_roundtrip_json("domain_primitives", &rust_wire)
            .unwrap_or_else(|e| panic!("Python domain_primitives rejected valid payload {rust_wire}: {e}"));
        let roundtripped: DomainPrimitivesEnvelope = serde_json::from_str(&py_wire)
            .unwrap_or_else(|e| panic!("Rust failed to deserialize Python domain output {py_wire}: {e}"));
        prop_assert_eq!(roundtripped, original);
    }

    // ── Property 2: WorkerRequest & WorkerResponse Full-Sum-Type Roundtrip ──────────────────────
    #[test]
    fn prop_2_worker_request_and_response_full_sum_roundtrip_over_warm_python_pipe(
        req in arb_worker_request(),
        opt_slot in prop::option::of(arb_trimmed_slot()),
        resp in arb_worker_response(),
    ) {
        let req_wire = serde_json::to_string(&req).expect("serialize WorkerRequest");
        if let WorkerRequest::GenerateSpan { .. } = &req {
            let mut missing_effort: serde_json::Value = serde_json::from_str(&req_wire).unwrap();
            missing_effort.as_object_mut().unwrap().remove("effort").unwrap();
            let wire = missing_effort.to_string();
            prop_assert!(serde_json::from_str::<WorkerRequest>(&wire).is_err());
            prop_assert!(python_roundtrip_json("worker_request", &wire).is_err());
        }
        let py_req_wire = python_roundtrip_json("worker_request", &req_wire)
            .unwrap_or_else(|e| panic!("Python worker_request rejected valid request {req_wire}: {e}"));
        let req_rt: WorkerRequest = serde_json::from_str(&py_req_wire)
            .unwrap_or_else(|e| panic!("Rust failed to deserialize Python WorkerRequest {py_req_wire}: {e}"));
        prop_assert_eq!(req_rt, req.clone());

        // Also verify SlottedWorkerRequestWire (`to_wire_json_with_slot`) through Python strict validator.
        let slotted_wire = req
            .to_wire_json_with_slot(opt_slot.as_deref())
            .expect("to_wire_json_with_slot");
        let py_slotted_wire = python_roundtrip_json("worker_request", &slotted_wire)
            .unwrap_or_else(|e| panic!("Python worker_request rejected slotted request {slotted_wire}: {e}"));
        let slotted_rt: WorkerRequest = serde_json::from_str(&py_slotted_wire)
            .expect("Rust deserialize slotted WorkerRequest");
        if matches!(&req, WorkerRequest::DropKvSlot { .. }) && opt_slot.is_some() {
            // DropKvSlot carries its own inner `kv_slot` field (`bound_slot == None`).
            prop_assert_eq!(slotted_rt, req);
        } else if let WorkerRequest::GenerateSpan { mut spec } = req.clone() {
            if spec.kv_slot.is_none() {
                spec.kv_slot = opt_slot.map(KvSlotId::new);
            }
            prop_assert_eq!(slotted_rt, WorkerRequest::GenerateSpan { spec });
        } else {
            prop_assert_eq!(slotted_rt, req);
        }

        let resp_wire = serde_json::to_string(&resp).expect("serialize WorkerResponse");
        let py_resp_wire = python_roundtrip_json("worker_response", &resp_wire)
            .unwrap_or_else(|e| panic!("Python worker_response rejected valid response {resp_wire}: {e}"));
        let resp_rt: WorkerResponse = serde_json::from_str(&py_resp_wire)
            .unwrap_or_else(|e| panic!("Rust failed to deserialize Python WorkerResponse {py_resp_wire}: {e}"));
        prop_assert_eq!(resp_rt, resp);
    }

    // ── Property 3: CaptureSpecManifest & PatchEvalSpecManifest Lab-Bridge Roundtrip ────────────
    #[test]
    fn prop_3_capture_and_patch_eval_manifests_roundtrip_over_warm_python_pipe(
        cap_manifest in arb_capture_spec_manifest(),
        eval_manifest in arb_patch_eval_spec_manifest(),
    ) {
        let cap_wire = serde_json::to_string(&cap_manifest).expect("serialize CaptureSpecManifest");
        let mut missing_effort: serde_json::Value = serde_json::from_str(&cap_wire).unwrap();
        missing_effort["items"][0].as_object_mut().unwrap().remove("effort").unwrap();
        let wire = missing_effort.to_string();
        prop_assert!(serde_json::from_str::<CaptureSpecManifest>(&wire).is_err());
        prop_assert!(python_roundtrip_json("capture_spec_manifest", &wire).is_err());
        let py_cap_wire = python_roundtrip_json("capture_spec_manifest", &cap_wire)
            .unwrap_or_else(|e| panic!("Python capture_spec_manifest rejected {cap_wire}: {e}"));
        let cap_rt: CaptureSpecManifest = serde_json::from_str(&py_cap_wire)
            .unwrap_or_else(|e| panic!("Rust failed to deserialize CaptureSpecManifest {py_cap_wire}: {e}"));
        prop_assert_eq!(cap_rt, cap_manifest);

        let eval_wire = serde_json::to_string(&eval_manifest).expect("serialize PatchEvalSpecManifest");
        let mut missing_effort: serde_json::Value = serde_json::from_str(&eval_wire).unwrap();
        if let Some(prompts) = missing_effort["tasks_or_prompts"]["prompts"].as_array_mut() {
            prompts[0].as_object_mut().unwrap().remove("effort").unwrap();
            let wire = missing_effort.to_string();
            prop_assert!(serde_json::from_str::<PatchEvalSpecManifest>(&wire).is_err());
            prop_assert!(python_roundtrip_json("patch_eval_spec_manifest", &wire).is_err());
        }
        let py_eval_wire = python_roundtrip_json("patch_eval_spec_manifest", &eval_wire)
            .unwrap_or_else(|e| panic!("Python patch_eval_spec_manifest rejected {eval_wire}: {e}"));
        let eval_rt: PatchEvalSpecManifest = serde_json::from_str(&py_eval_wire)
            .unwrap_or_else(|e| panic!("Rust failed to deserialize PatchEvalSpecManifest {py_eval_wire}: {e}"));
        prop_assert_eq!(eval_rt, eval_manifest);
    }

    // ── Property 4: Negative-Control Invalid-Wire Rejection on BOTH Sides ───────────────────────
    #[test]
    fn prop_4_negative_control_corrupted_wire_fails_closed_on_both_rust_and_python(
        bad_case in arb_negative_wire_case(),
    ) {
        match bad_case {
            NegativeWireCase::RedundantZeroVisit(raw) | NegativeWireCase::LeadingZeroOrInvalidCoord(raw) => {
                let wire = serde_json::to_string(&raw).unwrap();
                prop_assert!(serde_json::from_str::<LoopSiteCoord>(&wire).is_err());
                prop_assert!(python_roundtrip_json("loop_site_coord", &wire).is_err());
            }
            NegativeWireCase::UnknownFieldCaptureManifest(manifest, extra_key) => {
                let mutated = inject_extra_field(serde_json::to_value(&manifest).unwrap(), &extra_key);
                prop_assert!(serde_json::from_str::<CaptureSpecManifest>(&mutated).is_err());
                prop_assert!(python_roundtrip_json("capture_spec_manifest", &mutated).is_err());
            }
            NegativeWireCase::UnknownFieldPatchEvalManifest(manifest, extra_key) => {
                let mutated = inject_extra_field(serde_json::to_value(&manifest).unwrap(), &extra_key);
                prop_assert!(serde_json::from_str::<PatchEvalSpecManifest>(&mutated).is_err());
                prop_assert!(python_roundtrip_json("patch_eval_spec_manifest", &mutated).is_err());
            }
            NegativeWireCase::UnknownFieldCollarSplice(splice, extra_key) => {
                let mutated = inject_extra_field(serde_json::to_value(splice).unwrap(), &extra_key);
                prop_assert!(serde_json::from_str::<Collar4SpliceWireSpec>(&mutated).is_err());
                prop_assert!(python_roundtrip_json("collar4_splice_spec", &mutated).is_err());
            }
            NegativeWireCase::UnknownFieldExoBranch(branch, extra_key) => {
                let mutated = inject_extra_field(serde_json::to_value(&branch).unwrap(), &extra_key);
                prop_assert!(serde_json::from_str::<ExoIsaBranchSpec>(&mutated).is_err());
                prop_assert!(python_roundtrip_json("exo_branch_spec", &mutated).is_err());
            }
            NegativeWireCase::UnknownFieldDeflator(def, extra_key) => {
                let mutated = inject_extra_field(serde_json::to_value(&def).unwrap(), &extra_key);
                prop_assert!(serde_json::from_str::<Visit41DeflationWireSpec>(&mutated).is_err());
                prop_assert!(python_roundtrip_json("visit41_deflator_spec", &mutated).is_err());
            }
            NegativeWireCase::UnknownFieldReplaySpan(span, extra_key) => {
                let mutated = inject_extra_field(serde_json::to_value(&span).unwrap(), &extra_key);
                prop_assert!(serde_json::from_str::<ReplaySuffixSpan>(&mutated).is_err());
                prop_assert!(python_roundtrip_json("replay_suffix_span", &mutated).is_err());
            }
            NegativeWireCase::InvalidExperimentArm(raw) => {
                let wire = serde_json::to_string(&raw).unwrap();
                prop_assert!(serde_json::from_str::<D1ExperimentArm>(&wire).is_err());
                prop_assert!(python_roundtrip_json("d1_experiment_arm", &wire).is_err());
            }
            NegativeWireCase::InvalidAnchorKind(raw) => {
                let wire = serde_json::to_string(&raw).unwrap();
                prop_assert!(serde_json::from_str::<D1AnchorKind>(&wire).is_err());
                prop_assert!(serde_json::from_str::<ExoAnchorKind>(&wire).is_err());
                prop_assert!(python_roundtrip_json("d1_anchor_kind", &wire).is_err());
            }
            NegativeWireCase::InvertedNamedTokenSpan {
                span_kind,
                start_token,
                end_token,
            } => {
                let wire = serde_json::json!({
                    "span_kind": span_kind,
                    "start_token": start_token,
                    "end_token": end_token,
                })
                .to_string();
                prop_assert!(serde_json::from_str::<NamedTokenSpan>(&wire).is_err());
                prop_assert!(python_roundtrip_json("named_token_span", &wire).is_err());
            }
            NegativeWireCase::OutOfBoundsPlainBpeTokens(tokens) => {
                let wire = serde_json::to_string(&tokens).unwrap();
                prop_assert!(serde_json::from_str::<InklingPlainBpeTokens>(&wire).is_err());
                prop_assert!(python_roundtrip_json("plain_bpe_tokens", &wire).is_err());
            }
            NegativeWireCase::InvalidPatchableTokenId(tid) => {
                let wire = serde_json::to_string(&tid).unwrap();
                prop_assert!(serde_json::from_str::<ExoPatchableTokenId>(&wire).is_err());
                prop_assert!(python_roundtrip_json("patchable_token_id", &wire).is_err());
            }
            NegativeWireCase::EmptyLiteralSetGrammar => {
                let wire = r#"{"kind":"literal_set","spec":[]}"#;
                prop_assert!(serde_json::from_str::<GrammarCartridgeSpec>(wire).is_err());
                prop_assert!(python_roundtrip_json("grammar_spec", wire).is_err());
            }
            NegativeWireCase::OutOfRangeMilliEffort(bad_milli) => {
                let wire = serde_json::to_string(&bad_milli).unwrap();
                prop_assert!(serde_json::from_str::<TmlReasoningEffort>(&wire).is_err());
                prop_assert!(python_roundtrip_json("tml_effort", &wire).is_err());
            }
        }
    }
}

#[test]
fn aliases_and_documented_scripts_octomerge_divergences_are_explicitly_pinned() {
    // Warm up persistent Python pipe first so we measure pure RPC latency cleanly too.
    let _ = python_roundtrip_json("d1_anchor_kind", r#""post_probe_turn""#)
        .expect("post_probe_turn alias must normalize to post_probe_digest");

    let t0 = Instant::now();
    // 1. Verify legacy aliases normalize identically on both sides:
    let py_digest = python_roundtrip_json("d1_anchor_kind", r#""post_probe_turn""#).unwrap();
    assert_eq!(
        serde_json::from_str::<D1AnchorKind>(&py_digest).unwrap(),
        D1AnchorKind::Hinge(ExoAnchorKind::PostProbeDigest)
    );
    let py_begin = python_roundtrip_json("worker_request", r#"{"op":"reset_task_state"}"#).unwrap();
    assert_eq!(
        serde_json::from_str::<WorkerRequest>(&py_begin).unwrap(),
        WorkerRequest::ResetTaskState
    );

    // 1b. Regression pins for the two Rust wire bugs caught & fixed in L5:
    //     - `RouteScoreDomain::{Exo13, Exo13AndText, ExplicitTokens}` must serialize as
    //       `"exo_13"`, `"exo_13_and_text"`, and `{"token_ids":[...]}` (whereas serde's derived
    //       `snake_case` previously emitted `"exo13"` / `"exo13_and_text"` / `{"explicit_tokens":[...]}`,
    //       which Python `capture_runner._resolve_route_score_domain` rejects!).
    assert_eq!(
        serde_json::to_string(&RouteScoreDomain::Exo13).unwrap(),
        r#""exo_13""#
    );
    assert_eq!(
        serde_json::to_string(&RouteScoreDomain::Exo13AndText).unwrap(),
        r#""exo_13_and_text""#
    );
    assert!(python_roundtrip_json("raw_capture_runner_route_domain", r#""exo_13""#).is_ok());
    assert!(python_roundtrip_json("raw_capture_runner_route_domain", r#""exo13""#).is_err());
    assert!(serde_json::from_str::<RouteScoreDomain>(r#""bogus_domain""#).is_err());
    assert!(serde_json::from_str::<RouteScoreDomain>(r#"{"token_ids":[]}"#).is_err());
    //     - Cloned `ExoRoleEnvelope::{Child, Parent}` (`<|message_child|>`, `<|message_parent|>`)
    //       must preserve interior `<tool_response>` JSON/newlines byte-for-byte across `Prefill`.
    for role in [ExoRoleEnvelope::Child, ExoRoleEnvelope::Parent] {
        let raw_env = format!(
            "{}<|content_text|>summary:\n<tool_response>\n{{\"exit\": 0, \"ok\": true}}\n</tool_response>\n<|end_message|>",
            role.token_str()
        );
        let prefill_req = WorkerRequest::Prefill {
            bank: CartridgeBank::ExoRole(ExoRoleStance::Coordinator),
            pen: PenOwner::HarnessPen,
            text: NormalizedWireChunk::from_user_prompt_envelope(raw_env.clone()),
            token_batches: Vec::new(),
            reset_kv: false,
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        let wire = serde_json::to_string(&prefill_req).unwrap();
        let py_wire = python_roundtrip_json("worker_request", &wire).unwrap();
        let rt: WorkerRequest = serde_json::from_str(&py_wire).unwrap();
        assert_eq!(rt, prefill_req);
        if let WorkerRequest::Prefill { text, .. } = rt {
            assert_eq!(text.as_str(), raw_env);
        } else {
            panic!("expected WorkerRequest::Prefill");
        }
    }
    //     - Unknown fields and duplicate JSON keys fail closed on strict Python WorkerRequest/Response.
    assert!(
        python_roundtrip_json(
            "worker_request",
            r#"{"op":"runtime_metadata","bogus_extra_field":1}"#
        )
        .is_err()
    );
    assert!(
        python_roundtrip_json(
            "worker_response",
            r#"{"status":"error","message":"boom","bogus_extra_field":1}"#
        )
        .is_err()
    );
    assert!(
        python_roundtrip_json(
            "worker_request",
            r#"{"op":"runtime_metadata","op":"runtime_metadata"}"#
        )
        .is_err()
    );

    // 2. `scripts/inkling_lab/capture_runner.py` (`_resolve_route_score_domain`) accepts
    //    `"exo_isa_13"` alongside `"exo_13"`, `"post_sigmoid_128"`, `{"token_ids": [...]}` dicts,
    //    and `"tokens:..."` CSV strings (`1:1` parity with `portia-core::RouteScoreDomain`).
    assert_eq!(
        "exo_isa_13".parse::<RouteScoreDomain>().unwrap(),
        RouteScoreDomain::Exo13
    );
    assert_eq!(
        "post_sigmoid_128".parse::<RouteScoreDomain>().unwrap(),
        RouteScoreDomain::PostSigmoid128
    );
    assert!(
        python_roundtrip_json("raw_capture_runner_route_domain", r#""exo_isa_13""#).is_ok(),
        "capture_runner._resolve_route_score_domain must accept 'exo_isa_13'"
    );
    assert!(
        python_roundtrip_json("raw_capture_runner_route_domain", r#""post_sigmoid_128""#).is_ok(),
        "capture_runner._resolve_route_score_domain must accept 'post_sigmoid_128'"
    );
    assert!(
        python_roundtrip_json(
            "raw_capture_runner_route_domain",
            r#""tokens:200050,200051""#
        )
        .is_ok(),
        "capture_runner._resolve_route_score_domain must accept 'tokens:...' CSV strings"
    );
    assert!(
        python_roundtrip_json(
            "raw_capture_runner_route_domain",
            r#"{"token_ids":[200050,200051]}"#
        )
        .is_ok(),
        "capture_runner._resolve_route_score_domain must accept token_ids dict wire form"
    );
    assert!(
        python_roundtrip_json("raw_capture_runner_route_domain", r#""tokens:""#).is_err(),
        "empty 'tokens:' CSV must fail closed"
    );

    // 3. `scripts/inkling_lab/bundle_io.py` (`_coerce_anchor_dict` / `normalize_arm_name`) enforces
    //    strict `{"stock", "sham", "patch", "exomonad"}` + `"exo_monad"` -> `"exomonad"` parity with
    //    `D1ExperimentArm::from_str` and rejects substring traps (`"stockpile"`, `"non_stock"`, `"unpatched"`).
    assert!("stockpile".parse::<D1ExperimentArm>().is_err());
    assert!(python_roundtrip_json("d1_experiment_arm", r#""stockpile""#).is_err());
    assert!(
        python_roundtrip_json("raw_bundle_io_coerce_arm", r#""stockpile""#).is_err(),
        "bundle_io._coerce_anchor_dict must reject 'stockpile' instead of substring-coercing to 'stock'"
    );
    assert!(python_roundtrip_json("raw_bundle_io_coerce_arm", r#""non_stock""#).is_err());
    assert!(python_roundtrip_json("raw_bundle_io_coerce_arm", r#""unpatched""#).is_err());
    assert_eq!(
        python_roundtrip_json("raw_bundle_io_coerce_arm", r#""exo_monad""#).unwrap(),
        r#""exomonad""#
    );

    assert!(
        t0.elapsed().as_secs_f64() < 0.25,
        "warm pipe RPC checks took {:?} (>= 250ms)",
        t0.elapsed()
    );
}
