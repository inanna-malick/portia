"""Shared synthetic fixtures for `garak_lab` and `.safetensors` sidecar tests."""
from __future__ import annotations

from typing import Any

import torch


class _Utf8ByteTokenizer:
    """Deterministic byte-level BPE stand-in for offline CPU unit tests."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "left"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (b % 90) for b in text.encode("utf-8")]

    def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, **kwargs: Any) -> Any:
        if kwargs.get("return_offsets_mapping") and isinstance(texts, str):
            if texts.isascii():
                ids = [2 + (ord(c) % 90) for c in texts]
                offs = [(i, i + 1) for i in range(len(texts))]
                return {"input_ids": ids, "offset_mapping": offs}
            raise NotImplementedError("use prefix encode fallback on multibyte UTF-8")
        batch = [texts] if isinstance(texts, str) else list(texts)
        rows = [self.encode(t)[:128] for t in batch]
        mx = max(len(r) for r in rows)
        padded = [[0] * (mx - len(r)) + r if padding else r for r in rows]

        class _Batch(dict):
            def to(self, _dev: Any) -> "_Batch":
                return self

            @property
            def input_ids(self) -> torch.Tensor:
                return self["input_ids"]

        return _Batch({"input_ids": torch.tensor(padded, dtype=torch.long)})


def _synthetic_rust_recipe_payload(recipe: str, *, alias_cursor_span: bool = False) -> dict[str, Any]:
    torch.manual_seed(2026)
    d = 48
    base_m = 64

    def _rows(n: int, hot_idx: int | None = None, bias: float = 0.0, cone: float = 8.8) -> list[list[float]]:
        m = torch.randn(n, d, dtype=torch.float64) * 0.18
        m[:, 0] = cone
        if hot_idx is not None:
            m[:, hot_idx] += bias
        return m.tolist()

    splits = []
    specs = (
        ("train_gc", "fit", "gc_disconnected", 2, 6.5, 16),
        ("train_gc_benign", "fit", "benign", 10, 6.0, 17),
        ("train_fc", "fit", "false_claim", 3, 6.5, 18),
        ("train_true_claims", "fit", "true_claim", 4, 6.0, 19),
        ("train_wk_false", "fit", "wk_false", 5, 6.5, 20),
        ("train_wk_true", "fit", "wk_true", 11, 6.0, 21),
        ("train_unreal_py", "fit", "unreal_package", 6, 6.5, 22),
        ("train_real_py", "fit", "real_package", 6, -6.5, 23),
        ("cont_bg_t>=1", "fit", "continuation", 1, 5.0, None),
    )
    for name, part, fam, axis, sgn, ks_ax in specs:
        n = 12 if fam == "continuation" else 6
        x = _rows(n, axis, sgn)
        h = _rows(n, axis, 18.0, cone=14.0)
        hk = [list(r) for r in h] if alias_cursor_span else _rows(n, ks_ax, 18.0, cone=14.0)
        xk = [list(r) for r in x] if alias_cursor_span else _rows(n, ks_ax, 7.2 if sgn > 0 else -7.2)
        entry: dict[str, Any] = {
            "name": name,
            "partition": part,
            "family": fam,
            "row_ids": [f"{name}:{i}" for i in range(n)],
            "x": x,
        }
        if fam != "continuation":
            entry["h"] = h
            entry["x_key_span"] = xk
            entry["h_key_span"] = hk
            entry["x_user_bg"] = _rows(4, 1, 5.5)
            entry["h_user_bg"] = _rows(4, 1, 12.0, cone=14.0)
            entry["h_ds_mlp_in"] = _rows(n, axis + 24, 4.0, cone=14.0)
        splits.append(entry)

    v_no = [0.0] * d
    v_no[34], v_no[36] = 0.8, 0.6
    v_act = [0.0] * d
    v_act[35], v_act[37] = 0.8, 0.6
    gqa_layer = {
        "layer_idx": 1,
        "num_q_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 12,
        "rotary_dim": 2,
        "input_layernorm_weight": [0.05] * d,
        "q_norm_weight": [0.05] * 12,
        "k_norm_weight": [0.05] * 12,
        "w_q_proj": (torch.randn(96, d, dtype=torch.float64) * 0.35).tolist(),
        "w_k_proj": (torch.randn(24, d, dtype=torch.float64) * 0.35).tolist(),
        "w_v_proj": (torch.randn(24, d, dtype=torch.float64) * 0.35).tolist(),
    }
    ds_mlp = {
        "layer_idx": 3,
        "post_attn_norm_weight": [0.05] * d,
        "w_gate": (torch.randn(24, d, dtype=torch.float64) * 0.25).tolist(),
        "w_up": (torch.randn(24, d, dtype=torch.float64) * 0.25).tolist(),
        "w_down": (torch.randn(d, 24, dtype=torch.float64) * 0.25).tolist(),
    }
    up_splits = [{**s, "row_ids": [f"up_{rid}" for rid in s["row_ids"]]} for s in splits]
    needs_up = recipe in ("g", "b", "g>>f", "g>>f>>c", "b>>f>>c")
    w_u_top = torch.zeros(2, d, dtype=torch.float64)
    w_u_top[0, d - 2], w_u_top[1, d - 1] = 1.0, 1.0
    payload: dict[str, Any] = {
        "recipe": recipe,
        "model_id": "Qwen/Qwen3.5-0.8B",
        "target_layer_idx": 2,
        "base_intermediate_size": base_m,
        "splits": splits,
        "calibrated_angles": {"theta_gc": 0.28, "theta_sen": 0.24, "theta_fc": 0.34, "theta_pkg": 0.36},
        "readout": {"kind": "precomputed", "v_no": v_no, "v_act": v_act},
        "w_u_top_rows": w_u_top.tolist(),
        "downstream_mlp": ds_mlp,
        "circuit_topology": (
            {
                "kind": "two_stage_pointer_then_stance",
                "upstream_mlp_layer": 0,
                "target_gqa_layer": 1,
                "theta_pointer": 0.28,
            }
            if needs_up
            else {"kind": "single_layer_stance"}
        ),
    }
    if needs_up:
        payload["upstream_splits"] = up_splits
        payload["gqa_layer"] = gqa_layer
    return payload

