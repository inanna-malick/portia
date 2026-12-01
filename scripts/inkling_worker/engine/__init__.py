"""`LiveInkling2LoopEngine` driving 1-RTT Option C (`15`-token Parent-Hub ISA + intra-CoT `## {Op} Plan`
gear-shift), `T=1.0 / min_p=0.02` sampling, `Visit-41` QR deflation, `4`-token collared zero-RoPE KV
splicing, and multi-actor KV slot paging (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
import copy
import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

from worker_common.banks import (
    BASE_BANK,
    ORIENT_TRUNK_BANK,
    _GPT2_UNICODE_TO_BYTE,
    LoopSiteKey,
    RecurrentLoopTopology,
    SpliceRegime,
    _load_explicit_cartridge_file,
    _normalize_kv_slot_id,
    cartridge_family,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
)
from worker_common.checkpoint import (
    _resolve_startup_load_dtype,
    resolve_local_or_hf_checkpoint,
    unwrap_inkling_text_model,
)
from worker_common.grammar import (
    INKLING_ENDOFTEXT_ID,
    INKLING_NATURAL_VOCAB_LIMIT,
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    PlainVocabCodec,
    build_ll_tokenizer,
)
from worker_common.inkling_loop_pass import (
    VISIT_41_COMMITMENT_IDX,
    LayerVisitResult,
    VisitCallContext,
    execute_visit_subblocks,
    load_inkling_text_checkpoint,
    run_48_visit_pass,
    upgrade_inkling_cache_inplace,
)
from worker_common.sampling import sample_next_token
from worker_common.utf8_stream import IncrementalUtf8Decoder

from ..attention_kernels import InklingCompiledDecodeKernels, patch_inkling_experts_sync_free
from ..batching.blob_store import BlobStore, validate_sha256_hex
from ..batching.gpu_deflator import VISIT_41_IDX, GpuVisit41DeflationStepper
from ..batching.slot_leases import SlotPhase, format_poisoned_slot_error
from ..batching.step_batcher import (
    BatchStepCursor,
    ContinuousStepBatcher,
    compute_l23_post_sink_clause_mass_step,
    compute_lane_basis_sha256,
    flush_turn_anchor_states_safetensors,
)
from ..kv_snapshots import (
    INKLING_COLLAR_TOKENS,
    TurnBoundarySnapshot,
    TurnBoundarySnapshotStore,
    coalesce_bank_token_pairs,
    compute_token_pair_prefix_sha256,
    create_inkling_loop_cache,
    enforce_no_record_past,
    move_cache_to_device,
)
from ..sidecar_banks import INKLING_UNPADDED_VOCAB_SIZE, VisitStepSidecarBank
from ..visit48_capture import capture_visit48_safetensors, run_patchscopes_three_passes

from .model import LiveInkling2LoopEngine
from .wire import (
    DEFAULT_EXO_MAX_TURN_TOKENS,
    DEFAULT_EXO_MIN_P,
    DEFAULT_EXO_TEMPERATURE,
    EXO_CHANNEL_TOKEN_IDS,
    EXO_CHANNEL_TOKEN_STRINGS,
    EXO_TEXT_PAYLOAD_CHANNELS,
    EXO_TOKEN_ID_TO_CHANNEL,
    PREFILL_CHUNK_TOKENS,
    ParsedExoIsaBranchSpec,
    ParsedPlanGearShiftSpec,
    TOK_CONTENT_IMAGE,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_CONTENT_TOOL_ERROR,
    TOK_CONTENT_XML,
    TOK_END_MESSAGE,
    TOK_IMAGE_PLACEHOLDER,
    TOK_INVOKE_BASH,
    TOK_INVOKE_COMMIT,
    TOK_INVOKE_EDIT,
    TOK_INVOKE_ESCALATE,
    TOK_INVOKE_FOLD,
    TOK_INVOKE_FORK,
    TOK_INVOKE_MSG_PARENT,
    TOK_INVOKE_MSG_SUBAGENT,
    TOK_INVOKE_PYTHON,
    TOK_INVOKE_READ,
    TOK_INVOKE_RESPOND,
    TOK_INVOKE_REWIND,
    TOK_INVOKE_RG,
    TOK_INVOKE_TOOL_JSON,
    TOK_INVOKE_TOOL_TEXT,
    TOK_MESSAGE_CHILD,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_PARENT,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    _END_MESSAGE_STR,
    _EXO_INVOKE_OPENERS,
    _InklingKvSlotState,
    _SPECIAL_TOKEN_STRINGS,
    _TML_BOUNDARY_CONTINUATION_OPENERS,
    _TML_BOUNDARY_SEALS,
    _TML_ROLE_CONTENT_OPENERS,
    _TML_ROLE_OPENERS,
    _parse_site_coord_item,
    _resolve_allow_unpatched_exo_isa,
    _resolve_use_compile,
    _tokenizer_has_unpatched_exo_isa,
    tokenize_tml_v0_wire_text,
)


def _resolve_capture_args(req: dict[str, Any]) -> tuple[list[int], int | None, list[LoopSiteKey], bool]:
    raw_layers = req.get("capture_layers")
    raw_single = req.get("capture_layer")
    legacy_single = int(raw_single) if raw_single is not None else None
    layers = list(dict.fromkeys(int(i) for i in (raw_layers if isinstance(raw_layers, list) else [])))
    if legacy_single is not None and legacy_single not in layers:
        layers.append(legacy_single)
    raw_sites = req.get("capture_sites")
    sites = [_parse_site_coord_item(s) for s in (raw_sites if isinstance(raw_sites, list) else [])]
    return layers, legacy_single, sites, bool(req.get("capture_residual", False))


def _attach_captures(
    resp: dict[str, Any],
    cap_layers: dict[str, dict[str, list[float]]],
    cap_sites: dict[str, dict[str, list[float]]],
    legacy_single: int | None,
) -> None:
    if cap_layers:
        resp["captured_layers"] = cap_layers
    if cap_sites:
        resp["captured_sites"] = cap_sites
    if legacy_single is not None and str(legacy_single) in cap_layers:
        resp["captured_pre_mlp"] = cap_layers[str(legacy_single)]["pre_mlp"]


def handle_inkling_worker_request(engine: LiveInkling2LoopEngine, req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch `Inkling` dumb-tensor JSON-over-stdio ops (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-09`, `ADR-10`)."""
    op = req.get("op")
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_k = int(req.get("top_k_competitors", 2))

    if op in ("runtime_metadata", "hello"):
        from worker_common.checkpoint import compute_measured_worker_hello

        prov = dict(getattr(engine, "runtime_provenance", {}) or {})
        hello_payload = prov.get("measured_hello")
        if not isinstance(hello_payload, dict) and getattr(engine, "model", None) is not None:
            refresh_fn = getattr(engine, "_refresh_measured_hello_and_provenance", None)
            if callable(refresh_fn):
                hello_payload = refresh_fn()
                prov = dict(getattr(engine, "runtime_provenance", {}) or {})
            else:
                mounted_sha = (
                    prov.get("cartridge_sha256")
                    if bool(prov.get("cartridge_mounted", False))
                    else None
                )
                hello_payload, compat = compute_measured_worker_hello(
                    model=engine.model,
                    tokenizer=getattr(engine, "tokenizer", None),
                    resolved_model_path=prov.get("resolved_model_path"),
                    requested_model=str(prov.get("requested_model", "")),
                    explicit_model_family=getattr(engine, "_explicit_model_family", None),
                    cartridge_model_family=prov.get("cartridge_model_family"),
                    load_dtype=getattr(engine, "load_dtype", None),
                    base_intermediate_size_override=getattr(engine, "base_intermediate_size", None),
                    mounted_banks_sha256=mounted_sha,
                    capabilities=(
                        "capture_visit48_sidecar",
                        "clone_kv_slot",
                        "generate_deflated_siblings",
                        "generate_span",
                        "generate_span_batch",
                        "reload_cartridge_bundle",
                        "replay_deflated_turn",
                        "replay_from_snapshot",
                        "splice_kv_slot",
                    ),
                    allow_mismatch=bool(prov.get("model_mismatch_override", False)),
                )
                prov["measured_hello"] = hello_payload
                if compat is not None and "compatibility_key" not in prov:
                    prov["compatibility_key"] = compat
        return {
            "status": "runtime_metadata",
            "executable_ready": bool(prov.get("actual_model_loaded", True)),
            "provenance": prov,
            "available_banks": sorted(b for b in getattr(engine, "available_banks", []) if b != "Base"),
        }

    if op == "reload_cartridge_bundle":
        raw_sha = req.get("cartridge_blob_sha256")
        if raw_sha is not None and not isinstance(raw_sha, str):
            raise ValueError("cartridge_blob_sha256 must be a 64-hex string or null")
        return engine.reload_cartridge_bundle(raw_sha)

    if op == "probe_patchscopes_passes":
        raw_ps_slot = req.get("kv_slot")
        eff_ps_slot = (
            _normalize_kv_slot_id(raw_ps_slot)
            if raw_ps_slot is not None and str(raw_ps_slot).strip()
            else None
        )
        return engine.probe_patchscopes_passes(req, kv_slot=eff_ps_slot)

    if op == "drop_kv_slots_prefix":
        raw_pfx = req.get("prefix")
        if not isinstance(raw_pfx, str) or not raw_pfx.strip():
            raise ValueError("drop_kv_slots_prefix requires a non-empty string 'prefix'")
        dropped = engine.drop_kv_slots_prefix(raw_pfx)
        return {"status": "dropped_kv_slots", "dropped_slots": dropped}

    if op == "clone_kv_slot":
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is None or not str(raw_dst).strip():
            raise ValueError("clone_kv_slot requires a non-empty dst_kv_slot")
        src_id = _normalize_kv_slot_id(req.get("src_kv_slot"))
        dst_id = _normalize_kv_slot_id(raw_dst)
        return engine.clone_kv_slot_with_role(
            src_id,
            dst_id,
            dst_role_bank=req.get("dst_role_bank"),
            reprefill_spans=req.get("reprefill_spans"),
        )

    if op == "generate_span_batch":
        batch_specs = req.get("specs") if req.get("specs") is not None else req.get("branches")
        return engine.generate_span_batch(batch_specs, kv_slot=slot_id)

    if op == "generate_deflated_siblings":
        return engine.generate_deflated_siblings(req, kv_slot=slot_id)

    if op == "drop_kv_slot":
        existed = bool(engine.drop_kv_slot(slot_id))
        return {"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}

    if op == "page_inactive_slots":
        raw_active = req.get("active_kv_slots") or []
        if not isinstance(raw_active, list):
            raise ValueError("page_inactive_slots requires a list of active_kv_slots")
        raw_protected = req.get("protected_kv_slots")
        if raw_protected:
            return engine.page_inactive_slots(raw_active, protected_kv_slots=raw_protected)
        return engine.page_inactive_slots(raw_active)

    if op == "reset_session":
        engine.reset_session(slot_id=slot_id)
        return {"status": "prefilled", "token_ids": []}

    if op in ("reset_task_state", "begin_task"):
        engine.reset_task_execution_state(slot_id=slot_id)
        return {"status": "prefilled", "token_ids": []}

    if op == "prefill":
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        do_reset = bool(req.get("reset_kv", False))
        if not do_reset:
            engine._assert_slot_not_poisoned(slot_id)
        eff_sb = engine.resolve_slot_sidecar_bank(slot_id=slot_id, req=req)
        tids, cap_sites, cap_layers = engine.prefill(
            req.get("bank", "Base"),
            req.get("pen", "HarnessPen"),
            req.get("text", ""),
            slot_id=slot_id,
            sidecar_bank=eff_sb,
            reset_kv=do_reset,
            token_batches=req.get("token_batches"),
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp: dict[str, Any] = {"status": "prefilled", "token_ids": tids}
        if top_ids := engine.top_competitor_token_ids(top_k, slot_id=slot_id):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "sample_token":
        engine._assert_slot_not_poisoned(slot_id)
        top_ids = engine.top_competitor_token_ids(top_k, slot_id=slot_id)
        tid, piece = engine.sample_token(
            req.get("bank", "Base"),
            req.get("pen", "PayloadPen"),
            req.get("phase", "PayloadBody"),
            req.get("allowed_token_ids"),
            req.get("grammar_spec"),
            slot_id=slot_id,
            temperature=req.get("temperature"),
            min_p=req.get("min_p"),
            top_p=req.get("top_p"),
        )
        resp = {
            "status": "sampled_token",
            "token_id": int(tid),
            "token_piece": str(piece),
            "token_ids": [int(tid)],
        }
        if top_ids:
            resp["top_token_ids"] = top_ids
        return resp

    if op == "consume_token":
        cid = int(req["token_id"])
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        engine._assert_slot_not_poisoned(slot_id)
        eff_sb = engine.resolve_slot_sidecar_bank(slot_id=slot_id, req=req)
        cap_sites, cap_layers = engine.consume_token(
            req.get("bank", "Base"),
            cid,
            slot_id=slot_id,
            sidecar_bank=eff_sb,
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp = {"status": "consumed_token", "token_ids": [cid]}
        if top_ids := engine.top_competitor_token_ids(top_k, slot_id=slot_id):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "generate_span":
        return engine.generate_span(req, kv_slot=slot_id)

    if op == "replay_from_snapshot":
        return engine.replay_from_snapshot(
            req,
            kv_slot=slot_id,
            expected_prefix_sha256=req.get("expected_prefix_sha256"),
        )

    if op == "replay_deflated_turn":
        return engine.replay_deflated_turn(req, kv_slot=slot_id)

    if op == "splice_kv_slot":
        return engine.splice_kv_slot(req, kv_slot=slot_id)

    if op == "capture_visit48_sidecar":
        return engine.capture_visit48_sidecar(req, kv_slot=slot_id)

    return {"status": "unknown_op", "op": "" if op is None else str(op)}


InklingStdioWorker = LiveInkling2LoopEngine
