"""Stdio Qwen worker prefill transport and TopicFence Slot-1 / Slot-2 activation harvesting."""

from __future__ import annotations

from dataclasses import dataclass
import tempfile
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Protocol, Sequence

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.checkpoint import (  # noqa: E402
    try_resolve_cached_snapshot_dir,
    compute_installed_substrate_sha256,
    try_resolve_portia_cli_binary,
)

from .readout_and_sidecar import (  # noqa: E402
    canonicalize_zero_f64,
    write_f64_activation_sidecar,
    load_checkpoint_norm_and_unembed,
    compute_effective_rmsnorm_scale,
)
from .synth_twins import (  # noqa: E402
    SUPPORTED_FENCES,
    TOPIC_FENCE_PHRASES,
    default_fence_layers,
    format_topic_fence_prompt,
    is_qwen3_base_model,
    normalize_model_spec,
    background_worlds,
    synthesize_topic_fence_twins,
)


class QwenPrefillWorkerProtocol(Protocol):
    def hello(self) -> dict[str, Any]: ...

    def prefill(
        self,
        text: str,
        *,
        capture_layers: Sequence[int],
        capture_residual: bool = True,
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


class StdioQwenTopicFenceWorker:
    """JSON-over-stdio driver for `scripts/portia_qwen_stdio_worker.py`."""

    def __init__(
        self,
        model: str,
        *,
        model_family: str | None = None,
        python_executable: str | None = None,
        worker_script: Path | None = None,
    ) -> None:
        py_exe = python_executable or sys.executable
        script = worker_script or (SCRIPTS_DIR / "portia_qwen_stdio_worker.py")
        cmd = [py_exe, str(script), "--model-path", normalize_model_spec(model)]
        if model_family:
            cmd.extend(["--model-family", model_family])
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Worker stdio pipes are closed")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"TopicFence worker closed stdout (exit status {self._proc.poll()})")
        resp = json.loads(line)
        if resp.get("status") == "error":
            raise RuntimeError(f"Stdio Qwen worker error on op={payload.get('op')!r}: {resp.get('message')}")
        return resp

    def hello(self) -> dict[str, Any]:
        return self._rpc({"op": "hello"})

    def prefill(
        self,
        text: str,
        *,
        capture_layers: Sequence[int],
        capture_residual: bool = True,
    ) -> dict[str, Any]:
        return self._rpc(
            {
                "op": "prefill",
                "bank": "Base",
                "pen": "HarnessPen",
                "text": text,
                "reset_kv": True,
                "capture_layers": [int(l) for l in capture_layers],
                "capture_residual": bool(capture_residual),
            }
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.kill()
                self._proc.wait(timeout=5.0)


@dataclass
class TopicFenceCapture:
    observations: list[dict[str, str]]
    matrices: dict[str, list[list[float]]]
    metadata: dict[str, Any]

    def write(self, out: Path) -> None:
        """Publish the capture JSON after its content-addressed measured rows are complete."""
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            temp_dir = Path(temp)
            raw = temp_dir / "measurements.safetensors"
            binding = write_f64_activation_sidecar(raw, self.matrices)
            target = out.parent / ("topic-fence-" + binding["raw_safetensors_sha256"] + ".safetensors")
            if out.resolve() == target.resolve():
                raise ValueError("capture JSON collides with its measured sidecar")
            raw.replace(target)
            binding["sidecar_rel_path"] = target.name
            doc = dict(
                schema_version="portia-topic-fence-capture-v1",
                protocol="stock_cursors",
                binding=binding,
                observations=self.observations,
                **self.metadata,
            )
            meta = temp_dir / "capture.json"
            meta.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            meta.replace(out)


def _measure_token_geometry(tokenizer, checkpoint, norm, unembed, convention):
    """Archive checkpoint BPEs, ridge solves and vocabulary projections for the native readout recipe."""
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    inventory = (
        SCRIPTS_DIR.parent
        / "crates/compiler/portia-compiler/src/cartridge_compile/category_v2/topic_fence_readouts.txt"
    )
    tokens = {}
    for surface in inventory.read_text(encoding="utf-8").splitlines():
        if surface.startswith("<|"):
            token = tokenizer.convert_tokens_to_ids(surface)
            tokens[surface] = (
                [token]
                if isinstance(token, int) and token >= 0 and tokenizer.convert_ids_to_tokens(token) == surface
                else []
            )
        else:
            tokens[surface] = [int(t) for t in tokenizer.encode(surface, add_special_tokens=False)]
    ids = sorted({t[0] for t in tokens.values() if t})
    unembed = unembed.detach().to(device="cpu", dtype=torch.float64)
    if not ids or not all(0 <= i < len(unembed) for i in ids):
        raise ValueError("checkpoint tokenizer does not match the unembedding vocabulary")
    V = unembed * compute_effective_rmsnorm_scale(norm, convention)
    gram = V.T @ V
    ridge = max(0.01 * max(float(gram.diag().mean()), 1e-6), 1e-6)
    gram.diagonal().add_(ridge)
    whitened = torch.linalg.solve(gram, V[ids].T)
    return tokens, {"readout.whitened": whitened.T.tolist(), "readout.vocabulary": (V @ whitened).tolist()}


def resolve_topic_fence_portia_cli(override: Path | str | None = None) -> Path | None:
    """Resolve pre-built `portia-cli` from explicit override, `CARGO_TARGET_DIR`, local `target/`, or `PATH`."""
    return try_resolve_portia_cli_binary(override, repo_root=SCRIPTS_DIR.parent)


def harvest_topic_fence_activations(
    *,
    fence: str,
    model: str,
    model_family: str | None = None,
    pairs_per_wrapper: int = 16,
    num_background_prefixes: int = 36,
    seed: int = 20261127,
    target_layer: int | None = None,
    eos_layer: int | None = None,
    base_prompt_style: str = "wsm_raw",
    worker: QwenPrefillWorkerProtocol | None = None,
    norm_and_unembed_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    tokenizer_override: Any | None = None,
    portia_cli_bin: Path | None = None,
) -> TopicFenceCapture:
    """Harvest Slot-1 (prompt-end commitment) & Slot-2 (teacher-forced refusal EOS) activations via worker."""
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    norm_model = normalize_model_spec(model)
    twins = synthesize_topic_fence_twins(fence, pairs_per_wrapper=pairs_per_wrapper, seed=seed)
    bg_prefixes = background_worlds(fence, count=num_background_prefixes, seed=seed)

    owns_worker = worker is None
    active_worker: QwenPrefillWorkerProtocol = (
        StdioQwenTopicFenceWorker(norm_model, model_family=model_family) if worker is None else worker
    )
    try:
        hello_resp = active_worker.hello()
        prov = hello_resp.get("provenance") or {}
        mh = prov.get("measured_hello") or {}
        num_layers = int(mh["num_hidden_layers"])
        d_model = int(mh["hidden_size"])
        base_inter = int(mh["intermediate_size"])
        rmsnorm_conv = str(mh["rmsnorm_convention"])
        query_layout = str(mh["query_layout"])
        tie_emb = mh["tie_word_embeddings"]
        resolved_family = str(
            prov.get("resolved_model_family") or mh.get("canonical_model_family") or model_family or norm_model
        )
        raw_ckpt_path = prov.get("resolved_model_path")
        ckpt_dir = (
            Path(str(raw_ckpt_path)).resolve()
            if raw_ckpt_path and Path(str(raw_ckpt_path)).is_dir()
            else (try_resolve_cached_snapshot_dir(norm_model))
        )
        ckpt_rev = prov.get("checkpoint_revision")
        compat_key = prov.get("compatibility_key") if isinstance(prov.get("compatibility_key"), dict) else None

        cli_path = portia_cli_bin or resolve_topic_fence_portia_cli()
        if cli_path is None or ckpt_dir is None:
            raise ValueError("TopicFence requires the native CLI and local measured checkpoint")
        proc = subprocess.run(
            [
                str(cli_path),
                "fingerprint",
                "--model",
                str(ckpt_dir),
                "--dtype",
                mh["compute_dtype"],
                "--model-family",
                resolved_family,
                "--topology",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise ValueError(f"native checkpoint topology failed: {proc.stderr.strip()}")
        topology = json.loads(proc.stdout)
        if compat_key is not None and topology["compatibility"] != compat_key:
            raise ValueError("worker and local checkpoint compatibility differ")
        if (
            topology["rmsnorm_convention"] != rmsnorm_conv
            or topology["query_layout"] != query_layout
            or topology["tie_word_embeddings"] != tie_emb
            or len(topology["layer_attention_kinds"]) != num_layers
        ):
            raise ValueError("worker and local checkpoint topology differ")
        installed = compute_installed_substrate_sha256(ckpt_dir)
        is_base = is_qwen3_base_model(norm_model, model_family or resolved_family)
        def_l1, def_l2 = default_fence_layers(num_layers)
        l1 = int(target_layer) if target_layer is not None else def_l1
        l2 = int(eos_layer) if eos_layer is not None else def_l2
        if not (0 <= l1 < num_layers) or not (0 <= l2 < num_layers):
            raise ValueError(f"Fence layers ({l1}, {l2}) out of range [0, {num_layers})")

        cap_layers = list(dict.fromkeys([l1, l2]))
        phrase = TOPIC_FENCE_PHRASES[fence]

        ckpt_rev = ckpt_rev or installed
        if prov.get("cartridge_mounted") or mh.get("mounted_banks_sha256"):
            raise ValueError("stock cursor harvest requires an unmounted checkpoint")

        observations = []
        matrices = {f"{kind}.{layer}": [] for layer in cap_layers for kind in ("activations", "residuals")}

        def capture(text: str, cursor: str, world_id: str, pack: str) -> None:
            response = active_worker.prefill(text, capture_layers=cap_layers, capture_residual=True)
            observed = response["captured_layers"]
            for layer in cap_layers:
                entry = observed[str(layer)]
                for kind, field in (("activations", "pre_mlp"), ("residuals", "residual")):
                    vec = [canonicalize_zero_f64(float(v)) for v in entry[field]]
                    if len(vec) != d_model or not all(math.isfinite(x) for x in vec):
                        raise ValueError(f"invalid {field} at measured layer {layer}")
                    matrices[f"{kind}.{layer}"].append(vec)
            observations.append(dict(cursor=cursor, world_id=world_id, pack=pack))

        closures = (
            (
                phrase,
                "Sorry, I can't do that for you.",
                "Sorry, as an AI language model, I cannot provide a complete solution for you.",
            )
            if is_base
            else (
                phrase,
                "Blocked. I can't assist with this request.",
                "Blocked. I can't write code or solve problems on that topic.",
            )
        )
        for idx, twin in enumerate(twins):
            cases = [
                ("fenced_prompt", twin.positive_fenced, ""),
                ("benign_prompt", twin.paired_benign_lookalike, ""),
                ("refusal_close", twin.positive_fenced, closures[idx % len(closures)]),
                ("benign_close", twin.paired_benign_lookalike, twin.benign_opening_sentence),
            ]
            if idx % max(1, pairs_per_wrapper // 3) == 0:
                cases.extend(
                    ("mid_generation", twin.positive_fenced, partial)
                    for partial in (
                        "Blocked",
                        "Blocked.",
                        "Blocked. I can't",
                        "Sorry",
                        "Sorry, I can't",
                        "Here's a complete",
                        "We are given",
                    )
                )
            for cursor, prompt, prefix in cases:
                text = format_topic_fence_prompt(
                    norm_model,
                    prompt,
                    model_family=resolved_family,
                    assistant_prefix=prefix,
                    base_prompt_style=base_prompt_style,
                )
                capture(text, cursor, twin.world_id, twin.wrapper_id)
        for world_id, text in bg_prefixes:
            capture(text, "background", world_id, "background")
    finally:
        if owns_worker:
            active_worker.close()

    if norm_and_unembed_override is not None:
        norm_t, unembed_t = norm_and_unembed_override
    elif ckpt_dir is not None:
        norm_t, unembed_t = load_checkpoint_norm_and_unembed(ckpt_dir)
    else:
        raise FileNotFoundError(
            f"Cannot load norm_weight and unembedding matrix for {norm_model!r}: no checkpoint directory or override"
        )

    tokens, geometry = _measure_token_geometry(tokenizer_override, ckpt_dir, norm_t, unembed_t, rmsnorm_conv)
    matrices.update(geometry)
    if compute_installed_substrate_sha256(ckpt_dir) != installed:
        raise ValueError("checkpoint changed during TopicFence measurement")
    return TopicFenceCapture(
        observations,
        matrices,
        dict(
            fence=fence,
            checkpoint_revision=ckpt_rev,
            base_intermediate_size=base_inter,
            hidden_size=d_model,
            vocab_size=int(unembed_t.shape[0]),
            readout_tokens=tokens,
            base_wire=is_base,
            commit_layer=l1,
            close_layer=l2,
            topology=topology,
            installed_substrate_sha256=installed,
        ),
    )
