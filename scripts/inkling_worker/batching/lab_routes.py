"""Resident GPU `/lab/{hippocratic, capture, eval_patch}` FastAPI routes sharing the worker's
in-VRAM `Inkling2LoopForCausalLM` (`0` duplicate checkpoint reloads, bit-exact Base `W_0` restoration)."""
from __future__ import annotations

import asyncio
import copy
from http import HTTPStatus
import json
from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..sidecar_banks import VisitStepSidecarBank
from .blob_store import BlobNotFoundError

MAX_LAB_HTTP_BODY_BYTES: int = 16 * 1024 * 1024


def _json_error(
    status: HTTPStatus | int,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"status": "error", "message": message},
        status_code=int(status),
        headers=headers,
    )


async def _parse_json_object(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    raw_cl = request.headers.get("content-length")
    if raw_cl is not None:
        try:
            cl_val = int(raw_cl)
        except ValueError:
            return None, _json_error(
                HTTPStatus.BAD_REQUEST,
                "Invalid Content-Length",
                headers={"Connection": "close"},
            )
        if cl_val < 0:
            return None, _json_error(
                HTTPStatus.BAD_REQUEST,
                "Negative Content-Length",
                headers={"Connection": "close"},
            )
        if cl_val > MAX_LAB_HTTP_BODY_BYTES:
            return None, _json_error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Request body ({cl_val} bytes) exceeds 16 MiB limit ({MAX_LAB_HTTP_BODY_BYTES} bytes)",
                headers={"Connection": "close"},
            )

    chunks: list[bytes] = []
    read_total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        read_total += len(chunk)
        if read_total > MAX_LAB_HTTP_BODY_BYTES:
            return None, _json_error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Request body ({read_total} bytes) exceeds 16 MiB limit ({MAX_LAB_HTTP_BODY_BYTES} bytes)",
                headers={"Connection": "close"},
            )
        chunks.append(bytes(chunk))
    raw = b"".join(chunks)

    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
    except Exception as exc:  # noqa: BLE001
        return None, _json_error(HTTPStatus.BAD_REQUEST, f"Invalid JSON request body: {exc}")
    if not isinstance(parsed, dict):
        return None, _json_error(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")
    return parsed, None


def _run_with_restored_base_model(daemon: Any, work_fn: Any) -> Any:
    """Execute `work_fn()` under `daemon.lock` with `engine.sidecar_bank` unbound so `engine.model`
    starts as bit-exact Base `W_0` and restores the worker's mounted sidecar bank on exit."""
    engine = daemon.engine
    with daemon.lock:
        saved_bank = engine.sidecar_bank
        saved_bank.unbind_model()
        try:
            return work_fn()
        finally:
            engine.sidecar_bank = saved_bank
            saved_bank.bind_model(engine.model, engine.text_model)


def mount_lab_routes(app: FastAPI, daemon: Any) -> None:
    """Register `/lab/hippocratic`, `/lab/capture`, and `/lab/eval_patch` on `app`."""

    @app.post("/lab/hippocratic")
    async def post_lab_hippocratic(request: Request) -> JSONResponse:
        from inkling_lab.capture_runner import parse_tml_effort
        from inkling_lab.hippocratic import DEFAULT_KL_H_BUDGET_NATS, run_hippocratic_preflight

        daemon.touch_activity()
        body, err = await _parse_json_object(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]

        try:
            patch_sha = body.get("patch_blob_sha256")
            patch_path: Path | None = None
            if patch_sha is not None and str(patch_sha).strip():
                patch_path = daemon.blob_store.require_path(str(patch_sha).strip())

            cart_sha = body.get("cartridge_blob_sha256")
            cart_path: Path | None = None
            if cart_sha is not None and str(cart_sha).strip():
                cart_path = daemon.blob_store.require_path(str(cart_sha).strip())

            is_delta = bool(body.get("is_delta", False))
            kl_budget = float(
                body["kl_budget_nats"]
                if body.get("kl_budget_nats") is not None
                else DEFAULT_KL_H_BUDGET_NATS
            )
            prompts_per_hab = int(
                body["prompts_per_habitat"]
                if body.get("prompts_per_habitat") is not None
                else 2
            )
            max_new_tokens = int(
                body["max_new_tokens"] if body.get("max_new_tokens") is not None else 16
            )
            effort = (
                parse_tml_effort(body["effort"])
                if body.get("effort") is not None
                else 0.99
            )
            seed = int(body["seed"] if body.get("seed") is not None else 42)
            habitat_prompts = body.get("habitat_prompts")
        except BlobNotFoundError as exc:
            return _json_error(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, TypeError) as exc:
            return _json_error(HTTPStatus.BAD_REQUEST, str(exc))

        if not daemon.try_acquire_lab_exclusive():
            return _json_error(
                HTTPStatus.CONFLICT,
                "Cannot run /lab/hippocratic while active decode spans or another lab job are in flight",
            )
        try:
            def _job() -> dict[str, Any]:
                def _inner() -> dict[str, Any]:
                    return run_hippocratic_preflight(
                        model=daemon.engine.model,
                        tokenizer=daemon.engine.tokenizer,
                        patch_safetensors_path=patch_path,
                        is_delta=is_delta,
                        cartridge_manifest_path=cart_path,
                        habitat_prompts=habitat_prompts,
                        prompts_per_habitat=prompts_per_hab,
                        max_new_tokens=max_new_tokens,
                        effort=effort,
                        seed=seed,
                        kl_budget_nats=kl_budget,
                    )

                return _run_with_restored_base_model(daemon, _inner)

            report = await asyncio.to_thread(_job)
            return JSONResponse(report, status_code=int(HTTPStatus.OK))
        except (ValueError, KeyError) as exc:
            return _json_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            return _json_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
        finally:
            daemon.release_lab_exclusive()
            daemon.touch_activity()

    @app.post("/lab/capture")
    async def post_lab_capture(request: Request) -> JSONResponse:
        from inkling_lab.bundle_io import (
            ANCHORS_FILENAME,
            ATTN_SPANS_FILENAME,
            EXPERT_FIRES_FILENAME,
            STATES_FILENAME,
            validate_unified_bundle,
        )
        from inkling_lab.capture_runner import run_capture_spec

        daemon.touch_activity()
        body, err = await _parse_json_object(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]

        spec = body.get("spec")
        if not isinstance(spec, dict):
            return _json_error(HTTPStatus.BAD_REQUEST, "/lab/capture requires a JSON object in 'spec'")

        try:
            arm = str(body.get("arm") or "stock")
            run_id = str(body.get("run_id") or "capture_v2_3")
            active_bank = str(body.get("active_bank") or "Base")
            cart_sha_raw = body.get("cartridge_blob_sha256")
            cart_sha = str(cart_sha_raw).strip() if cart_sha_raw is not None and str(cart_sha_raw).strip() else None
            cart_path = daemon.blob_store.require_path(cart_sha) if cart_sha is not None else None
        except BlobNotFoundError as exc:
            return _json_error(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, TypeError) as exc:
            return _json_error(HTTPStatus.BAD_REQUEST, str(exc))

        if not daemon.try_acquire_lab_exclusive():
            return _json_error(
                HTTPStatus.CONFLICT,
                "Cannot run /lab/capture while active decode spans or another lab job are in flight",
            )
        try:
            def _job() -> dict[str, Any]:
                eng = daemon.engine

                def _inner() -> dict[str, Any]:
                    temp_sc_bank: VisitStepSidecarBank | None = None
                    if cart_path is not None:
                        raw_cart = json.loads(cart_path.read_bytes())
                        gate_cap = float(getattr(eng.text_config, "mlp_gate_softcap", 4.0))
                        up_cap = float(getattr(eng.text_config, "mlp_up_softcap", 25.0))
                        temp_sc_bank = VisitStepSidecarBank.from_cartridge_manifest(
                            raw_cart,
                            d_model=eng.d_model,
                            base_m=eng.base_intermediate_size,
                            topology=eng.topology,
                            gate_cap=gate_cap,
                            up_cap=up_cap,
                            device=eng.device,
                        )
                        temp_sc_bank.bind_model(eng.model, eng.text_model)
                    try:
                        daemon.blob_store.blob_dir.mkdir(parents=True, exist_ok=True)
                        with tempfile.TemporaryDirectory(
                            dir=daemon.blob_store.blob_dir, prefix=".lab_cap_"
                        ) as tmp_dir_str:
                            b_paths = run_capture_spec(
                                spec,
                                model=eng.model,
                                tokenizer=eng.tokenizer,
                                out_dir_override=tmp_dir_str,
                                arm=arm,
                                run_id=run_id,
                                sidecar_bank=temp_sc_bank,
                                active_bank=active_bank,
                            )
                            summary = validate_unified_bundle(tmp_dir_str)
                            sha_a, _ = daemon.blob_store.commit_local_file(b_paths.anchors_parquet)
                            sha_e, _ = daemon.blob_store.commit_local_file(b_paths.expert_fires_parquet)
                            sha_s, _ = daemon.blob_store.commit_local_file(b_paths.attn_spans_parquet)
                            sha_st, _ = daemon.blob_store.commit_local_file(b_paths.states_safetensors)
                    finally:
                        if temp_sc_bank is not None:
                            temp_sc_bank.unbind_model()

                    return {
                        "status": "ok",
                        "bundle_blobs": {
                            ANCHORS_FILENAME: sha_a,
                            EXPERT_FIRES_FILENAME: sha_e,
                            ATTN_SPANS_FILENAME: sha_s,
                            STATES_FILENAME: sha_st,
                        },
                        "worker_receipt": {
                            "run_id": run_id,
                            "arm": arm,
                            "active_bank": active_bank,
                            "cartridge_blob_sha256": cart_sha,
                            "provenance": dict(getattr(eng, "runtime_provenance", {})),
                            **summary,
                        },
                    }

                return _run_with_restored_base_model(daemon, _inner)

            payload = await asyncio.to_thread(_job)
            return JSONResponse(payload, status_code=int(HTTPStatus.OK))
        except (ValueError, KeyError) as exc:
            return _json_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            return _json_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
        finally:
            daemon.release_lab_exclusive()
            daemon.touch_activity()

    @app.post("/lab/eval_patch")
    async def post_lab_eval_patch(request: Request) -> JSONResponse:
        from inkling_lab.bundle_io import (
            ANCHORS_FILENAME,
            ATTN_SPANS_FILENAME,
            EXPERT_FIRES_FILENAME,
            STATES_FILENAME,
        )
        from inkling_lab.patch_eval import run_patch_eval_spec

        daemon.touch_activity()
        body, err = await _parse_json_object(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]

        raw_spec = body.get("spec")
        if not isinstance(raw_spec, dict):
            return _json_error(HTTPStatus.BAD_REQUEST, "/lab/eval_patch requires a JSON object in 'spec'")
        raw_arm_blobs = body.get("arm_blobs")
        if raw_arm_blobs is None:
            arm_blobs: dict[str, Any] = {}
        elif isinstance(raw_arm_blobs, dict):
            arm_blobs = raw_arm_blobs
        else:
            return _json_error(HTTPStatus.BAD_REQUEST, "/lab/eval_patch 'arm_blobs' must be an object")

        spec_copy = copy.deepcopy(raw_spec)
        arms_obj = spec_copy.setdefault("arms", {})
        if not isinstance(arms_obj, dict):
            return _json_error(HTTPStatus.BAD_REQUEST, "spec.arms must be a JSON object")

        try:
            run_id = str(body.get("run_id") or "patch_eval_v2_3")
            for arm_name, raw_sha in arm_blobs.items():
                if not isinstance(raw_sha, str) or not raw_sha.strip():
                    raise ValueError(f"arm_blobs[{arm_name!r}] must be a non-empty 64-hex sha256 string")
                resolved_path = str(daemon.blob_store.require_path(raw_sha.strip()))
                arm_entry = arms_obj.setdefault(str(arm_name), {})
                if not isinstance(arm_entry, dict):
                    raise ValueError(f"spec.arms[{arm_name!r}] must be a JSON object")
                w_spec = arm_entry.setdefault("weights", {})
                if not isinstance(w_spec, dict):
                    raise ValueError(f"spec.arms[{arm_name!r}].weights must be a JSON object")
                w_spec["path"] = resolved_path
                w_kind = str(w_spec.get("kind") or "").strip().lower()
                if w_kind == "cartridge_manifest" or "manifest_path" in w_spec:
                    w_spec["manifest_path"] = resolved_path
                else:
                    if not w_kind or w_kind == "unpatched_stock":
                        w_spec["kind"] = "safetensors_overlay"
                    if str(w_spec.get("kind", "")).lower() == "safetensors_overlay":
                        w_spec["safetensors_path"] = resolved_path
        except BlobNotFoundError as exc:
            return _json_error(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, TypeError) as exc:
            return _json_error(HTTPStatus.BAD_REQUEST, str(exc))

        if not daemon.try_acquire_lab_exclusive():
            return _json_error(
                HTTPStatus.CONFLICT,
                "Cannot run /lab/eval_patch while active decode spans or another lab job are in flight",
            )
        try:
            def _job() -> dict[str, Any]:
                eng = daemon.engine

                def _inner() -> dict[str, Any]:
                    daemon.blob_store.blob_dir.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(
                        dir=daemon.blob_store.blob_dir, prefix=".lab_eval_"
                    ) as tmp_dir_str:
                        tmp_dir = Path(tmp_dir_str)
                        report_dict = run_patch_eval_spec(
                            spec_copy,
                            model=eng.model,
                            tokenizer=eng.tokenizer,
                            out_dir_override=tmp_dir,
                            run_id=run_id,
                        )
                        bundle_files = (
                            ANCHORS_FILENAME,
                            EXPERT_FIRES_FILENAME,
                            ATTN_SPANS_FILENAME,
                            STATES_FILENAME,
                        )
                        bundle_blobs: dict[str, str] | None = None
                        if all((tmp_dir / fname).is_file() for fname in bundle_files):
                            bundle_blobs = {
                                fname: daemon.blob_store.commit_local_file(tmp_dir / fname)[0]
                                for fname in bundle_files
                            }
                        return {
                            "status": "ok",
                            "bundle_blobs": bundle_blobs,
                            "report": report_dict,
                        }

                return _run_with_restored_base_model(daemon, _inner)

            payload = await asyncio.to_thread(_job)
            return JSONResponse(payload, status_code=int(HTTPStatus.OK))
        except (ValueError, KeyError) as exc:
            return _json_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            return _json_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
        finally:
            daemon.release_lab_exclusive()
            daemon.touch_activity()


__all__ = ["mount_lab_routes"]
