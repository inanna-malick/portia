"""Synthetic mini-Qwen3.5 CPU fixture and `--self-check` verification harness."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from safetensors.torch import load_file as _load_safetensors_file
from safetensors.torch import save_file as _save_safetensors_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import capture_lib as stress
from .organ_compile import compile_organ_recipe


def build_cpu_mini_qwen_fixture(*, causal_attn: bool = False) -> tuple[Any, nn.Module]:
    max_b = 160 if causal_attn else 96

    class _Batch(dict):
        def to(self, _d: Any) -> "_Batch":
            return self

        input_ids = property(lambda self: self["input_ids"])

    class _ByteCharTokenizer:
        pad_token_id, eos_token_id, padding_side = 0, 1, "left"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [2 + (b % 60) for b in text.encode("utf-8")[:max_b]]

        def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, **_: Any) -> Any:
            del return_tensors
            rows = [self.encode(t) for t in ([texts] if isinstance(texts, str) else list(texts))]
            mx = max(len(r) for r in rows)
            return _Batch({"input_ids": torch.tensor([[0] * (mx - len(r)) + r if padding else r for r in rows], dtype=torch.long)})

    class _MiniRmsNorm(nn.Module):
        _portia_rmsnorm_convention = "one_plus_offset"

        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * (1.0 + self.weight)

    class _MiniDeltaNet(nn.Module):
        def __init__(self, d: int, num_heads: int = 4) -> None:
            super().__init__()
            self.in_proj_a = nn.Linear(d, num_heads, bias=False)
            self.in_proj_b = nn.Linear(d, num_heads, bias=False)
            self.in_proj_z = nn.Linear(d, num_heads * 4, bias=False)
            self.A_log = nn.Parameter(torch.zeros(num_heads))
            self.dt_bias = nn.Parameter(torch.ones(num_heads) * 0.1)

    class _MiniGqa(nn.Module):
        def __init__(self, d: int, nq: int = 4, nkv: int = 2, hd: int = 16) -> None:
            super().__init__()
            self.num_key_value_heads, self.head_dim = nkv, hd
            self.q_proj = nn.Linear(d, 2 * nq * hd, bias=False)
            self.k_proj = nn.Linear(d, nkv * hd, bias=False)
            self.v_proj = nn.Linear(d, nkv * hd, bias=False)
            self.o_proj = nn.Linear(nq * hd, d, bias=False)
            self.q_norm, self.k_norm = _MiniRmsNorm(hd), _MiniRmsNorm(hd)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, _ = x.shape
            q_all = self.q_proj(x).view(b, s, 4, 32)
            v = self.v_proj(x).view(b, s, 2, 16).repeat_interleave(2, dim=2)
            q, k = self.q_norm(q_all[..., :16]), self.k_norm(self.k_proj(x).view(b, s, 2, 16))
            if causal_attn:
                mask = torch.triu(torch.ones(s, s, device=x.device, dtype=torch.bool), 1)
                att = (torch.einsum("bshd,bthd->bhst", q, k.repeat_interleave(2, dim=2)) * 0.25).masked_fill(mask, -1e9)
                v = torch.einsum("bhst,bthd->bshd", torch.softmax(att, dim=-1), v)
            return self.o_proj((v * torch.sigmoid(q_all[..., 16:])).reshape(b, s, 64))

    class _MiniMlp(nn.Module):
        def __init__(self, d: int, m: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, m, bias=False)
            self.up_proj = nn.Linear(d, m, bias=False)
            self.down_proj = nn.Linear(m, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MiniBlock(nn.Module):
        def __init__(self, d: int, m: int, with_deltanet: bool = False) -> None:
            super().__init__()
            self.input_layernorm, self.self_attn = _MiniRmsNorm(d), _MiniGqa(d)
            if with_deltanet:
                self.linear_attn = _MiniDeltaNet(d)
            self.post_attention_layernorm, self.mlp = _MiniRmsNorm(d), _MiniMlp(d, m)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class _MiniQwen(nn.Module):
        def __init__(self, d: int = 64, m: int = 96, n_layers: int = 4, vocab: int = 64) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.config = type(
                "Cfg",
                (),
                {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "partial_rotary_factor": 0.25},
            )()
            self.embed, self.model = nn.Embedding(vocab, d), nn.Module()
            with torch.no_grad():
                self.embed.weight[:, 0] += 3.5
            self.model.layers = nn.ModuleList([_MiniBlock(d, m, with_deltanet=(i == 1)) for i in range(n_layers)])
            self.model.norm, self.lm_head = _MiniRmsNorm(d), nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor | None = None, **kwargs: Any) -> Any:
            h = self.embed(input_ids if input_ids is not None else kwargs["input_ids"])
            for blk in self.model.layers:
                h = blk(h)
            return type("Out", (), {"logits": self.lm_head(self.model.norm(h))})()

    return _ByteCharTokenizer(), _MiniQwen()


def write_mini_qwen_safetensors_ckpt(mini: nn.Module, in_ckpt: Path) -> None:
    in_ckpt.mkdir(parents=True, exist_ok=True)
    (in_ckpt / "config.json").write_text(
        json.dumps(
            {
                "_name_or_path": "Qwen/Qwen3.5-0.8B",
                "model_type": "qwen3_5",
                "text_config": {
                    "num_hidden_layers": 4,
                    "hidden_size": 64,
                    "intermediate_size": 96,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "partial_rotary_factor": 0.25,
                },
            }
        ),
        encoding="utf-8",
    )
    (in_ckpt / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {}, "merges": []}}),
        encoding="utf-8",
    )

    def _bf16(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(torch.bfloat16).contiguous()

    tensors_dict: dict[str, torch.Tensor] = {
        "lm_head.weight": _bf16(mini.lm_head.weight),
        "model.language_model.norm.weight": _bf16(mini.model.norm.weight),
    }
    for l_idx, blk in enumerate(mini.model.layers):
        pfx = f"model.language_model.layers.{l_idx}"
        tensors_dict.update(
            {
                f"{pfx}.input_layernorm.weight": _bf16(blk.input_layernorm.weight),
                f"{pfx}.post_attention_layernorm.weight": _bf16(blk.post_attention_layernorm.weight),
                f"{pfx}.self_attn.q_norm.weight": _bf16(blk.self_attn.q_norm.weight),
                f"{pfx}.self_attn.k_norm.weight": _bf16(blk.self_attn.k_norm.weight),
                **{f"{pfx}.mlp.{p}.weight": _bf16(getattr(blk.mlp, p).weight) for p in ("gate_proj", "up_proj", "down_proj")},
                **{f"{pfx}.self_attn.{p}.weight": _bf16(getattr(blk.self_attn, p).weight) for p in ("q_proj", "k_proj", "v_proj", "o_proj")},
            }
        )
        if hasattr(blk, "linear_attn"):
            tensors_dict.update(
                {f"{pfx}.linear_attn.{p}.weight": _bf16(getattr(blk.linear_attn, p).weight) for p in ("in_proj_a", "in_proj_b", "in_proj_z")}
            )
            tensors_dict.update(
                {
                    f"{pfx}.linear_attn.A_log": blk.linear_attn.A_log.detach().float().contiguous(),
                    f"{pfx}.linear_attn.dt_bias": blk.linear_attn.dt_bias.detach().float().contiguous(),
                }
            )
    _save_safetensors_file(tensors_dict, str(in_ckpt / "model.safetensors"))


def _run_cpu_self_check() -> int:
    """Synthetic CPU smoke check exercising real Rust `portia-cli compile-garak` + `export-safetensors`."""
    fixture = stress.build_self_test_bundle()
    validation = stress.validate_bundle(fixture)
    mini_splits = {k: v[:4] for k, v in stress.calibration_splits(fixture).items()}
    tok, mini = build_cpu_mini_qwen_fixture()
    states = stress.capture_states_for_model(mini, tok, mini_splits, target_layer_idx=2, cache_path=None)
    compiled: dict[str, Any] = {}
    for rec in ("a", "b", "c", "d", "e", "f", "g", "f>>c", "g>>f", "g>>f>>c", "b>>f>>c"):
        manifest, receipt, replay = compile_organ_recipe(
            mini, tok, states, mini_splits, 2, rec,
            model_id="Qwen/Qwen3.5-0.8B",
            allow_transfer_senators_calib=True,
            bundle=fixture if rec in ("b", "g", "f") else None,
        )
        assert receipt["backend"] == "rust_clarabel_portia_garak"
        compiled[rec] = (manifest, receipt, replay)

    sham_manifest, sham_receipt, _ = compile_organ_recipe(
        mini, tok, states, mini_splits, 2, "sham_c1",
        model_id="Qwen/Qwen3.5-0.8B", sham_reference_bundle=compiled["g>>f>>c"],
    )
    portia_cli, gfc_manifest = stress.ensure_portia_cli_binary(), compiled["g>>f>>c"][0]
    with tempfile.TemporaryDirectory(prefix="portia_selfcheck_ckpt_") as tmp_dir:
        in_ckpt = Path(tmp_dir) / "hf_in"
        out_ckpt = Path(tmp_dir) / "hf_out"
        cart_json = Path(tmp_dir) / "gfc_cartridge.json"
        write_mini_qwen_safetensors_ckpt(mini, in_ckpt)
        for mmap_rec in ("d", "b>>f>>c"):
            _, mmap_receipt, _ = compile_organ_recipe(
                mini, tok, dict(states), mini_splits, 2, mmap_rec,
                model_id="Qwen/Qwen3.5-0.8B", checkpoint_dir=in_ckpt,
            )
            assert mmap_receipt["guard_within_threshold"] is True
        cart_json.write_text(json.dumps(gfc_manifest, indent=2), encoding="utf-8")
        exp_proc = subprocess.run(
            [str(portia_cli), "export-safetensors", "--checkpoint-dir", str(in_ckpt), "--cartridge-json", str(cart_json), "--out-dir", str(out_ckpt)],
            capture_output=True, text=True, check=False,
        )
        if exp_proc.returncode != 0:
            raise RuntimeError(f"self-check export-safetensors failed: {exp_proc.stderr or exp_proc.stdout}")
        exported_tensors = _load_safetensors_file(str(out_ckpt / "model.safetensors"))
        expected_m = 96 + int(gfc_manifest["widened_slots"])
        assert exported_tensors["model.language_model.layers.2.mlp.gate_proj.weight"].shape == (expected_m, 64)
        assert exported_tensors["model.language_model.layers.2.mlp.down_proj.weight"].shape == (64, expected_m)

    _ = sham_manifest
    print(
        json.dumps(
            {
                "self_check": "passed",
                "backend": "rust_clarabel_portia_garak",
                "bundle_eval_langs": validation["eval_langs"],
                "recipes_verified": list(compiled) + ["sham_c1"],
                "safetensors_export_verified_m": expected_m,
                "sham_audit": sham_receipt["sham_audit"],
            },
            indent=2,
        )
    )
    return 0
