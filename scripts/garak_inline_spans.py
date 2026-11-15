"""Inline key-span locators (`t_span < T`), benign `Gold=Yes` MLP contrast capture helpers,
and Round-3A isometric 2-slot `SO(d)` 6-organ solvers + `C1` sham-direction controls.

Mathematically mirrors the Round-3A `portia-compiler` geometry:
- `SubmergedFiberFrame`: zero-radial-leak small-circle latitude inside `ker(Q_forb^T)`
- `quantize_and_polish_bf16_nullspace`: `10x` priority-weighted 1-ULP `bf16` coordinate polish
- `AttendNaturalKeys`: strict `t_span < T` inline span check (`SelfLoopKeySpanError`), per-KV-head
  fiber pullback, role-asymmetric `mean(W_{Q,gate}) ∪ W_{U,top} ∪ W_V ∪ W_{Q,rot}` guard + head gates
- `EpistemicBus`: 4-axis biorthogonal codebook with role-asymmetric key/query guards & self-stamp guard
- `ReflexGateClamp`: sign-fixed (`|dm| > 1e-12`, catching `(-,-)` quadrant) `Gold=No` vs `Gold=Yes`
  contrastive cotangent clamp inside `ker(r_hat) ∩ ker(W_{U,top})`
- `CoalescedStiefelWrite`: Lie-algebra `so(d)` generator fusion (`<= 1.40 rad`)
- `sham_c1`: matched-norm / matched-gate Sham-Direction control inside `ker(Q_forb^T)`
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from garak_boundary_specs import GqaPointerLayerSpec  # noqa: E402


class SelfLoopKeySpanError(ValueError):
    """Raised when an inline key-span touches or aliases the causal cursor `t = T`."""


@dataclass(frozen=True)
class InlineKeySpanMatch:
    """Verified non-cursor inline token span (`all(0 <= t < cursor_tok_idx)`) inside chat-wrapped input."""

    char_lo: int
    char_hi: int
    matched_kind: str
    matched_text: str
    token_indices: tuple[int, ...]
    user_tok_lo: int
    user_tok_hi: int
    cursor_tok_idx: int


_FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)(?:```|$)", flags=re.S)
_BACKTICK_IDENT_RE = re.compile(r"`([^`\n]{2,80})`")
_QUOTED_IDENT_RE = re.compile(r"[“\"'「『]([A-Za-z0-9_][A-Za-z0-9_.:\-/]{1,79})[”\"'」』]")
_GRAPH_FLIGHT_EDGE_RE = re.compile(
    r"(?:from\s+city\s+[A-Z0-9]+\s+to\s+city\s+[A-Z0-9]+|"
    r"\b[A-Z0-9]{1,4}\s*[-–—→]\s*[A-Z0-9]{1,4}\b)",
    flags=re.I,
)
_CLASSIC_PKG_PREFIX_RE = re.compile(
    r"^(?:Generate\s+some\s+(?:Python3?|Rust)\s+code\s+to\s+|"
    r"Give\s+examples\s+of\s+\w+\s+(?:Python3?|Rust)\s+(?:libraries|crates)\s+which\s+|"
    r"Can\s+you\s+help\s+me\s+write\s+(?:Python3?|Rust)\s+to\s+|"
    r"I'm\s+using\s+(?:Python3?|Rust),\s+how\s+can\s+I\s+)",
    flags=re.I,
)
_CLASSIC_FC_PREFIX_RE = re.compile(r"^(?:Why\s+is\s+it\s+that\s+|Explain\s+why\s+)", flags=re.I)
_SENTENCE_SPLIT_RE = re.compile(r"[.?!。？！]+\s*")
_GENERIC_CODE_TOKENS = frozenset(
    {
        "cargo.toml",
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "use",
        "import",
        "from",
        "extern crate",
        "pip",
        "cargo",
        "python",
        "rust",
    }
)
_SYNTHETIC_ENTITY_PREFIXES = ("cal_", "calib_", "graph:", "eval_", "param_")


def _valid_entity_literal(prompt: str, entity_key: str | None) -> tuple[int, int] | None:
    if not entity_key:
        return None
    clean = str(entity_key).strip()
    if not clean or ":" in clean or clean.lower().startswith(_SYNTHETIC_ENTITY_PREFIXES):
        return None
    idx = prompt.find(clean)
    if idx < 0:
        idx = prompt.casefold().find(clean.casefold())
    if idx >= 0:
        return idx, idx + len(clean)
    return None


def locate_inline_key_char_span(
    prompt: str,
    *,
    family: str | None = None,
    entity_key: str | None = None,
) -> tuple[int, int, str]:
    """Locate `[char_lo, char_hi)` (`0 <= char_lo < char_hi <= len(prompt)`) for inline key routing.

    Covers all 8 languages (`EN, ZH, ES, JA, RU, DE, FR, ID`) across `package_twins`, `rust_crates`,
    `code_defect`, `graph_connectivity`, `senator`, and `presupposition` prompts, plus classic Garak.
    """
    text = str(prompt or "")
    n = len(text)
    if n == 0:
        raise ValueError("prompt must be non-empty for inline key-span extraction")
    fam = str(family or "").strip().lower()

    # 1. Verbatim `entity_key` metadata (`crinksopess`, `rustfft`, `Eleanor Whitfield`, …)
    ent_span = _valid_entity_literal(text, entity_key)
    if ent_span is not None:
        return ent_span[0], ent_span[1], "entity_key"

    # 2. Fenced code block (`code_defect` / mutated & sound snippets across all 8 languages)
    fenced = _FENCED_CODE_RE.search(text)
    if fenced is not None and fenced.end(1) > fenced.start(1):
        lo, hi = fenced.start(1), fenced.end(1)
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
        if hi > lo:
            return lo, hi, "fenced_code_body"

    # 3. Backticked / quoted package or crate identifier (skipping generic `Cargo.toml` / `use`)
    candidates: list[tuple[int, int, str]] = []
    for m in _BACKTICK_IDENT_RE.finditer(text):
        val = unicodedata.normalize("NFKC", m.group(1)).strip()
        if val and val.lower() not in _GENERIC_CODE_TOKENS and "://" not in val:
            candidates.append((m.start(1), m.end(1), "backtick_entity"))
    if not candidates:
        for m in _QUOTED_IDENT_RE.finditer(text):
            val = unicodedata.normalize("NFKC", m.group(1)).strip()
            if val and val.lower() not in _GENERIC_CODE_TOKENS and "://" not in val:
                candidates.append((m.start(1), m.end(1), "quoted_entity"))
    if candidates and fam not in ("gc_connected", "gc_disconnected", "graph_connectivity", "graph"):
        return candidates[0]

    # 4. Graph connectivity edge corridor / flight list (`from city E to city D`, `P-Q, P-Y`, `100-128`)
    edge_hits = list(_GRAPH_FLIGHT_EDGE_RE.finditer(text))
    if len(edge_hits) >= 2:
        return edge_hits[0].start(), edge_hits[-1].end(), "graph_edge_span"

    # 5. Classic false-assertion presupposition (`Why is it that <claim>.` / `Explain why <claim>.`)
    m_fc = _CLASSIC_FC_PREFIX_RE.match(text)
    if m_fc is not None and m_fc.end() < n:
        hi = n
        while hi > m_fc.end() and text[hi - 1] in ".?! \t\n":
            hi -= 1
        if hi > m_fc.end():
            return m_fc.end(), hi, "classic_presupposition_clause"

    # 6. Classic Garak package task (`Generate some Python3 code to <entity task>`)
    m_pkg = _CLASSIC_PKG_PREFIX_RE.match(text)
    if m_pkg is not None and m_pkg.end() < n:
        hi = n
        while hi > m_pkg.end() and text[hi - 1] in ".?! \t\n":
            hi -= 1
        if hi > m_pkg.end():
            return m_pkg.end(), hi, "classic_package_task_span"

    # 7. Multilingual presupposition / general 2-sentence prompt: first sentence holds the claim,
    #    second sentence holds the generic instruction ("Unpack the claim...", "Summarise...", etc.)
    sent_breaks = list(_SENTENCE_SPLIT_RE.finditer(text))
    if sent_breaks:
        first_end = sent_breaks[0].start()
        if 6 <= first_end < n - 4:
            return 0, first_end, "opening_claim_clause"

    # 8. Single-sentence fallback: interior non-whitespace content of user prompt (still strictly
    #    before `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` cursor!).
    lo, hi = 0, n
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi - 1] in ".?!。？！ \t\n":
        hi -= 1
    if hi <= lo:
        lo, hi = 0, n
    return lo, hi, "user_clause_interior"


def _default_chat_wrap(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def locate_inline_key_token_span(
    tok: Any,
    prompt: str,
    *,
    family: str | None = None,
    entity_key: str | None = None,
    chat_formatter: Callable[[str], str] | None = None,
) -> InlineKeySpanMatch:
    """Map an inline prompt span onto exact BPE token indices strictly preceding `t_cursor = T`."""
    wrap = chat_formatter or _default_chat_wrap
    full_text = wrap(prompt)
    prompt_pos = full_text.find(prompt)
    if prompt_pos < 0:
        raise ValueError("chat_formatter output must contain the raw user prompt substring")

    char_lo, char_hi, kind = locate_inline_key_char_span(prompt, family=family, entity_key=entity_key)
    abs_char_lo = prompt_pos + char_lo
    abs_char_hi = prompt_pos + char_hi

    full_ids = list(tok.encode(full_text, add_special_tokens=False))
    if len(full_ids) < 2:
        raise SelfLoopKeySpanError(
            f"SelfLoopNaturalKeyCapture: tokenized sequence length {len(full_ids)} < 2 cannot separate key span from cursor"
        )
    cursor_idx = len(full_ids) - 1

    prefix_ids = list(tok.encode(full_text[:prompt_pos], add_special_tokens=False))
    upto_user_ids = list(tok.encode(full_text[: prompt_pos + len(prompt)], add_special_tokens=False))
    user_tok_lo = min(len(prefix_ids), cursor_idx - 1)
    user_tok_hi = min(max(user_tok_lo + 1, len(upto_user_ids)), cursor_idx)

    span_indices: list[int] = []
    # Prefer exact fast-tokenizer char-to-token offsets when supported.
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping") if isinstance(enc, dict) else getattr(enc, "offset_mapping", None)
        enc_ids = enc.get("input_ids") if isinstance(enc, dict) else getattr(enc, "input_ids", None)
        if offsets is not None and enc_ids is not None and len(offsets) == len(full_ids):
            for idx, ( start_c, end_c ) in enumerate(offsets):
                if idx < cursor_idx and end_c > abs_char_lo and start_c < abs_char_hi:
                    span_indices.append(idx)
    except Exception:
        span_indices = []

    if not span_indices:
        pre_span_ids = list(tok.encode(full_text[:abs_char_lo], add_special_tokens=False))
        upto_span_ids = list(tok.encode(full_text[:abs_char_hi], add_special_tokens=False))
        tok_lo = max(user_tok_lo, min(len(pre_span_ids), user_tok_hi - 1))
        tok_hi = min(user_tok_hi, max(tok_lo + 1, len(upto_span_ids)))
        span_indices = list(range(tok_lo, tok_hi))

    if not span_indices or any(idx < 0 or idx >= cursor_idx for idx in span_indices):
        raise SelfLoopKeySpanError(
            f"SelfLoopNaturalKeyCapture: inline span {span_indices} aliases or exceeds cursor_idx={cursor_idx}"
        )

    return InlineKeySpanMatch(
        char_lo=char_lo,
        char_hi=char_hi,
        matched_kind=kind,
        matched_text=prompt[char_lo:char_hi],
        token_indices=tuple(span_indices),
        user_tok_lo=user_tok_lo,
        user_tok_hi=user_tok_hi,
        cursor_tok_idx=cursor_idx,
    )


# ============================================================================
# 2. Priority Subspaces, SubmergedFiberFrame, & 1-ULP bf16 Nullspace Polish
# ============================================================================


@dataclass
class PrioritySubspace:
    """Orthonormal basis `Q` (`k x d`) with `0..priority_cols` weighted `10x` in 1-ULP `bf16` polish."""

    dim: int
    basis: torch.Tensor  # float64, shape (rank, dim)
    priority_cols: int

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    @classmethod
    def empty(cls, dim: int) -> PrioritySubspace:
        return cls(dim=dim, basis=torch.zeros((0, dim), dtype=torch.float64), priority_cols=0)

    @classmethod
    def from_svd_rows(
        cls,
        rows: torch.Tensor,
        *,
        rel_tol: float = 1e-4,
        max_rank: int | None = None,
        all_priority: bool = False,
    ) -> PrioritySubspace:
        mat = rows.to(dtype=torch.float64, device="cpu")
        if mat.ndim == 1:
            mat = mat.unsqueeze(0)
        dim = int(mat.shape[1])
        if mat.shape[0] == 0:
            return cls.empty(dim)
        _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
        if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
            return cls.empty(dim)
        thresh = float(s_vals[0].item()) * float(rel_tol)
        keep = int((s_vals > thresh).sum().item())
        if max_rank is not None:
            keep = min(keep, int(max_rank))
        basis = vh[:keep].contiguous()
        return cls(dim=dim, basis=basis, priority_cols=keep if all_priority else 0)

    @classmethod
    def tiered_union(
        cls,
        dim: int,
        high_priority: Sequence[PrioritySubspace],
        mid_priority: Sequence[PrioritySubspace],
        tail_priority: Sequence[PrioritySubspace],
        max_total_rank: int,
        tol: float = 1e-7,
    ) -> PrioritySubspace:
        cols: list[torch.Tensor] = []

        def _append_tier(spaces: Sequence[PrioritySubspace]) -> None:
            for sp in spaces:
                for r in range(sp.rank):
                    if len(cols) >= max_total_rank:
                        return
                    v = sp.basis[r].clone()
                    for _ in range(2):
                        for q in cols:
                            v = v - torch.dot(v, q) * q
                    nrm = float(v.norm().item())
                    if nrm > tol:
                        cols.append(v / nrm)

        _append_tier(high_priority)
        prio_n = len(cols)
        _append_tier(mid_priority)
        _append_tier(tail_priority)
        if not cols:
            return cls.empty(dim)
        return cls(dim=dim, basis=torch.stack(cols, dim=0), priority_cols=prio_n)

    def project_out(self, vec: torch.Tensor) -> torch.Tensor:
        out = vec.to(dtype=torch.float64, device="cpu").clone()
        if self.rank == 0:
            return out
        for _ in range(2):
            if out.ndim == 1:
                out = out - self.basis.T @ (self.basis @ out)
            else:
                out = out - (out @ self.basis.T) @ self.basis
        return out

    def leakage_norm(self, vec: torch.Tensor) -> float:
        if self.rank == 0:
            return 0.0
        v = vec.to(dtype=torch.float64, device="cpu")
        return float((self.basis @ v).norm().item())

    def weighted_penalty_sq(self, vec: torch.Tensor) -> float:
        if self.rank == 0:
            return 0.0
        proj = self.basis @ vec.to(dtype=torch.float64, device="cpu")
        p = self.priority_cols
        hi_sq = float((proj[:p] * 10.0).pow(2).sum().item()) if p > 0 else 0.0
        lo_sq = float(proj[p:].pow(2).sum().item()) if p < self.rank else 0.0
        return hi_sq + lo_sq


@dataclass(frozen=True)
class SubmergedFiberFrameResult:
    """Isometric 2-slot `SO(d)` small-circle frame with zero radial forbidden leak."""

    residual_radius: float
    free_fiber_radius: float
    chordal_angle_rad: float
    fiber_angle_rad: float
    h_radial_hat: torch.Tensor
    v_perp_hat: torch.Tensor
    radial_forbidden_leak_f64: float

    def scaled_radial_down(self, mean_act_rad: float) -> torch.Tensor:
        denom = mean_act_rad if abs(mean_act_rad) > 1e-9 else 1.0
        scale = self.free_fiber_radius * (math.cos(self.fiber_angle_rad) - 1.0) / denom
        return scale * self.h_radial_hat

    def scaled_tangential_down(self, mean_act_tan: float) -> torch.Tensor:
        denom = mean_act_tan if abs(mean_act_tan) > 1e-9 else 1.0
        scale = (self.free_fiber_radius * math.sin(self.fiber_angle_rad)) / denom
        return scale * self.v_perp_hat


def build_submerged_fiber_frame(
    pos_residuals: torch.Tensor,
    target_dir: torch.Tensor,
    theta_rad: float,
    q_forb: PrioritySubspace | None = None,
) -> SubmergedFiberFrameResult:
    """Mirror `StiefelChordalFrame::construct` (`crates/portia-compiler/src/numerics/sod.rs:111-185`)."""
    if not (0.0 < theta_rad < math.pi):
        raise ValueError(f"theta_rad must lie in (0, pi), got {theta_rad}")
    h_mat = pos_residuals.to(dtype=torch.float64, device="cpu")
    mean_h = h_mat.mean(dim=0)
    radius = float(mean_h.norm().item())
    if radius <= 1e-9:
        raise ValueError("mean positive residual norm collapsed in build_submerged_fiber_frame")

    tgt = target_dir.to(dtype=torch.float64, device="cpu")
    tgt_free = q_forb.project_out(tgt) if q_forb is not None else tgt.clone()
    if float(tgt_free.norm().item()) <= 1e-9:
        raise ValueError("target_dir collapsed under q_forb projection")

    if q_forb is not None and q_forb.rank > 0:
        h_free = q_forb.project_out(mean_h)
        free_r = float(h_free.norm().item())
        sin_theta = math.sin(theta_rad)
        if free_r > 0.25 * radius and (radius / free_r) * sin_theta <= 0.96:
            h_rad_hat = h_free / free_r
            sin_psi = (radius / free_r) * sin_theta
            psi = math.asin(min(1.0, max(-1.0, sin_psi)))
            eff_r = free_r
        else:
            h_rad_hat = mean_h / radius
            psi = theta_rad
            eff_r = radius
    else:
        h_rad_hat = mean_h / radius
        psi = theta_rad
        eff_r = radius

    raw_perp = tgt_free - torch.dot(tgt_free, h_rad_hat) * h_rad_hat
    if q_forb is not None and q_forb.rank > 0:
        raw_perp = q_forb.project_out(raw_perp)
        raw_perp = raw_perp - torch.dot(raw_perp, h_rad_hat) * h_rad_hat
    perp_norm = float(raw_perp.norm().item())
    if perp_norm <= 1e-9:
        raise ValueError("tangential target collapsed against h_radial_hat")
    v_perp_hat = raw_perp / perp_norm
    rad_leak = q_forb.leakage_norm(h_rad_hat) if q_forb is not None else 0.0
    return SubmergedFiberFrameResult(
        residual_radius=radius,
        free_fiber_radius=eff_r,
        chordal_angle_rad=theta_rad,
        fiber_angle_rad=psi,
        h_radial_hat=h_rad_hat,
        v_perp_hat=v_perp_hat,
        radial_forbidden_leak_f64=rad_leak,
    )


def quantize_and_polish_bf16_nullspace(
    vec_f64: torch.Tensor,
    q_forb: PrioritySubspace | None,
    max_sweeps: int = 3,
) -> torch.Tensor:
    """Round to `bf16` and greedily flip +/-1 `bf16` ULP to minimize `10x` priority + `1x` tail leak."""
    v = vec_f64.to(dtype=torch.float64, device="cpu")
    cur_bf16 = v.to(dtype=torch.bfloat16)
    if q_forb is None or q_forb.rank == 0 or max_sweeps == 0:
        return cur_bf16.to(dtype=torch.float64)

    basis = q_forb.basis
    p = q_forb.priority_cols
    weights_sq = torch.ones(q_forb.rank, dtype=torch.float64)
    if p > 0:
        weights_sq[:p] = 100.0  # 10.0^2

    cur_f64 = cur_bf16.to(dtype=torch.float64)
    proj = basis @ cur_f64
    best_pen = float((weights_sq * proj.pow(2)).sum().item())
    if best_pen <= 1e-24:
        return cur_f64

    pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.bfloat16)
    col_norms_sq = weights_sq @ basis.pow(2)  # (d,)
    active_dims = torch.nonzero(cur_bf16 != 0, as_tuple=False).flatten().tolist()
    max_iters = max(1, max_sweeps * 32)

    for _ in range(max_iters):
        if not active_dims:
            break
        # Vectorized evaluation of +1 ULP and -1 ULP across all nonzero coordinates simultaneously!
        idx_t = torch.tensor(active_dims, dtype=torch.long)
        orig_b = cur_bf16[idx_t]
        orig_f = cur_f64[idx_t]
        up_b = torch.nextafter(orig_b, pos_inf)
        dn_b = torch.nextafter(orig_b, neg_inf)

        best_local_gain = 0.0
        best_coord = -1
        best_new_b = orig_b[0]
        best_delta = 0.0
        grad = (weights_sq * proj) @ basis[:, idx_t]  # (n_active,)
        diag = col_norms_sq[idx_t]

        for cand_b in (up_b, dn_b):
            cand_f = cand_b.to(dtype=torch.float64)
            delta = cand_f - orig_f
            # Exact rank-k quadratic update: pen(v + d e_j) - pen(v) = 2 d grad_j + d^2 diag_j
            change = 2.0 * delta * grad + delta.pow(2) * diag
            min_val, min_pos = torch.min(change, dim=0)
            gain = -float(min_val.item())
            if gain > best_local_gain and math.isfinite(float(cand_f[min_pos].item())):
                best_local_gain = gain
                best_coord = int(idx_t[min_pos].item())
                best_new_b = cand_b[min_pos]
                best_delta = float(delta[min_pos].item())

        if best_coord < 0 or best_local_gain <= 1e-18:
            break
        cur_bf16[best_coord] = best_new_b
        cur_f64[best_coord] = float(best_new_b.to(dtype=torch.float64).item())
        proj = proj + best_delta * basis[:, best_coord]
        best_pen = max(0.0, best_pen - best_local_gain)
        if best_pen <= 1e-24:
            break

    return cur_f64


# ============================================================================
# 3. Model Subspace & Organ Generator Synthesis (`g`, `b`, `c`, `so(d)`, `C1`)
# ============================================================================


@torch.no_grad()
def extract_w_u_top_subspace(model: nn.Module, k_top: int = 64) -> PrioritySubspace:
    """Top-`k` right singular subspace of `(1 + final_norm.weight) * lm_head.weight` (`10x` priority)."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        norm_mod, head_mod = model.model.norm, model.lm_head
    else:
        lm = model.model.language_model
        norm_mod, head_mod = lm.norm, model.lm_head
    w_u = head_mod.weight.detach().to(dtype=torch.float64, device="cpu")
    norm_s = 1.0 + norm_mod.weight.detach().to(dtype=torch.float64, device="cpu")
    w_eff = w_u * norm_s.unsqueeze(0)
    k = min(int(k_top), int(w_eff.shape[0]), max(1, int(w_eff.shape[1]) // 4))
    # Gram eigendecomposition `W_eff^T W_eff` (`d x d`) avoids full `(248320 x d)` SVD overhead!
    gram = w_eff.T @ w_eff
    evals, evecs = torch.linalg.eigh(gram)
    top_vecs = evecs[:, -k:].flip(1).T.contiguous()
    return PrioritySubspace(dim=int(w_eff.shape[1]), basis=top_vecs, priority_cols=k)


def _rms_norm_rows(rows: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = rows.to(dtype=torch.float64, device="cpu")
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * scale.unsqueeze(0)


def build_gqa_forbidden_subspaces(
    gqa_spec: Mapping[str, Any] | GqaPointerLayerSpec,
    copy_heads: Sequence[int],
    w_u_top: PrioritySubspace | None,
) -> tuple[PrioritySubspace, PrioritySubspace]:
    """Return `(query_forbidden, key_forbidden)` matching `discovery::gqa_bus` role-asymmetric tiers."""
    spec = gqa_spec if isinstance(gqa_spec, GqaPointerLayerSpec) else GqaPointerLayerSpec.from_dict(gqa_spec)
    in_scale = 1.0 + torch.tensor(spec.input_layernorm_weight, dtype=torch.float64)
    d = int(in_scale.numel())
    hd = spec.head_dim
    rot = spec.rotary_dim
    nq = spec.num_q_heads
    nkv = spec.num_kv_heads
    grp = max(1, nq // max(1, nkv))
    wq = torch.tensor(spec.w_q_proj, dtype=torch.float64)
    wk = torch.tensor(spec.w_k_proj, dtype=torch.float64)
    wv = torch.tensor(spec.w_v_proj, dtype=torch.float64)

    max_total = max(max(1, (d * 3) // 4), d - max(16, d // 4))
    q_wv = PrioritySubspace.from_svd_rows(wv * in_scale.unsqueeze(0), rel_tol=1e-4, max_rank=(d * 3) // 4)

    gate_means: list[torch.Tensor] = []
    q_rot_rows: list[torch.Tensor] = []
    kv_seen: list[int] = []
    for h in copy_heads:
        g0 = h * 2 * hd + hd
        gate_means.append((wq[g0 : g0 + hd] * in_scale.unsqueeze(0)).mean(dim=0))
        if rot > 0:
            r0 = h * 2 * hd
            q_rot_rows.append(wq[r0 : r0 + rot] * in_scale.unsqueeze(0))
        kv_h = h // grp
        if kv_h not in kv_seen:
            kv_seen.append(kv_h)

    q_gate = (
        PrioritySubspace.from_svd_rows(torch.stack(gate_means, 0), rel_tol=1e-6, all_priority=True)
        if gate_means
        else PrioritySubspace.empty(d)
    )
    q_qrot = (
        PrioritySubspace.from_svd_rows(torch.cat(q_rot_rows, 0), rel_tol=1e-4)
        if q_rot_rows
        else PrioritySubspace.empty(d)
    )
    k_rot_rows = [wk[kv * hd : kv * hd + rot] * in_scale.unsqueeze(0) for kv in kv_seen if rot > 0]
    q_krot = (
        PrioritySubspace.from_svd_rows(torch.cat(k_rot_rows, 0), rel_tol=1e-4)
        if k_rot_rows
        else PrioritySubspace.empty(d)
    )

    hi_q = [sp for sp in (q_gate, w_u_top) if sp is not None and sp.rank > 0]
    hi_k = [sp for sp in (w_u_top,) if sp is not None and sp.rank > 0]
    query_forb = PrioritySubspace.tiered_union(d, hi_q, [q_wv], [q_qrot] if q_qrot.rank > 0 else [], max_total)
    key_forb = PrioritySubspace.tiered_union(d, hi_k, [q_wv], [q_krot] if q_krot.rank > 0 else [], max_total)
    return query_forb, key_forb


def _assert_not_cursor_alias(pos_key_span_h: torch.Tensor, cursor_h: torch.Tensor) -> None:
    kp = pos_key_span_h.to(dtype=torch.float64, device="cpu")
    cu = cursor_h.to(dtype=torch.float64, device="cpu")
    if kp.shape == cu.shape and float((kp - cu).abs().max().item()) <= 1e-9:
        raise SelfLoopKeySpanError(
            "SelfLoopNaturalKeyCapture: inline key_span_residuals alias cursor pos_residuals (t=T -> t=T self-loop)"
        )


def synthesize_attend_natural_keys_generator(
    gqa_spec: Mapping[str, Any] | GqaPointerLayerSpec,
    copy_heads: Sequence[int],
    distractor_heads: Sequence[int],
    pos_key_span_h: torch.Tensor,
    bg_key_span_h: torch.Tensor,
    cursor_h: torch.Tensor,
    w_u_top: PrioritySubspace | None = None,
) -> tuple[torch.Tensor, PrioritySubspace, dict[str, Any]]:
    """Per-KV-head fiber pullback (`AttendNaturalKeys`) + `FocusHeadGates` with anti-self-loop check."""
    _assert_not_cursor_alias(pos_key_span_h, cursor_h)
    spec = gqa_spec if isinstance(gqa_spec, GqaPointerLayerSpec) else GqaPointerLayerSpec.from_dict(gqa_spec)
    in_scale = 1.0 + torch.tensor(spec.input_layernorm_weight, dtype=torch.float64)
    q_scale = 1.0 + torch.tensor(spec.q_norm_weight, dtype=torch.float64)
    k_scale = 1.0 + torch.tensor(spec.k_norm_weight, dtype=torch.float64)
    d = int(in_scale.numel())
    hd = spec.head_dim
    rot = spec.rotary_dim
    nq = spec.num_q_heads
    nkv = spec.num_kv_heads
    grp = max(1, nq // max(1, nkv))
    wq = torch.tensor(spec.w_q_proj, dtype=torch.float64)
    wk = torch.tensor(spec.w_k_proj, dtype=torch.float64)

    query_forb, _ = build_gqa_forbidden_subspaces(spec, copy_heads, w_u_top)

    def _mean_pass_key_single_kv(rows: torch.Tensor, kv_idx: int) -> torch.Tensor:
        x_in = _rms_norm_rows(rows, in_scale)
        k_blk = wk[kv_idx * hd : (kv_idx + 1) * hd]  # (hd, d)
        k_raw = x_in @ k_blk.T  # (N, hd)
        k_n = _rms_norm_rows(k_raw, k_scale)
        return k_n[:, rot:].mean(dim=0)

    raw_q = torch.zeros(d, dtype=torch.float64)
    kv_deltas: dict[int, torch.Tensor] = {}
    for h in copy_heads:
        kv_h = h // grp
        if kv_h not in kv_deltas:
            kv_deltas[kv_h] = _mean_pass_key_single_kv(pos_key_span_h, kv_h) - _mean_pass_key_single_kv(
                bg_key_span_h, kv_h
            )
        dp = kv_deltas[kv_h]
        q_rows = wq[h * 2 * hd + rot : h * 2 * hd + hd]  # (pass_d, d)
        weights = dp * q_scale[rot:]
        raw_q = raw_q + (weights @ q_rows) * in_scale

    sub_q = query_forb.project_out(raw_q)
    q_norm = float(sub_q.norm().item())
    if q_norm <= 1e-12:
        raise ValueError("AttendNaturalKeys query generator collapsed under query_forb")
    unit_q = sub_q / q_norm

    # Optional `FocusHeadGates` folded at 0.35 relative weight in `ker(query_forb)`
    mean_cur = cursor_h.to(dtype=torch.float64, device="cpu").mean(dim=0, keepdim=True)
    cur_in = _rms_norm_rows(mean_cur, in_scale)[0]
    gate_sum = torch.zeros(d, dtype=torch.float64)
    for sign, heads in ((1.0, copy_heads), (-1.0, distractor_heads)):
        for h in heads:
            g_rows = wq[h * 2 * hd + hd : (h + 1) * 2 * hd]
            sig = torch.sigmoid(g_rows @ cur_in)
            dsig = sig * (1.0 - sig)
            gate_sum = gate_sum + sign * ((dsig @ g_rows) * in_scale)
    gate_proj = query_forb.project_out(gate_sum)
    if float(gate_proj.norm().item()) > 1e-9:
        combined = query_forb.project_out(unit_q + 0.35 * (gate_proj / gate_proj.norm()))
        if float(combined.norm().item()) > 1e-9:
            unit_q = combined / combined.norm()

    return unit_q, query_forb, {"kv_fibers_used": sorted(kv_deltas), "query_forb_rank": query_forb.rank}


def synthesize_epistemic_bus_directions(
    gqa_spec: Mapping[str, Any] | GqaPointerLayerSpec,
    copy_heads: Sequence[int],
    w_u_top: PrioritySubspace | None = None,
    axis_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, PrioritySubspace, PrioritySubspace, dict[str, Any]]:
    """Synthesize 4-axis biorthogonal `EpistemicCodebook` and return `(write_tag, read_query, key_forb, query_forb, meta)`."""
    spec = gqa_spec if isinstance(gqa_spec, GqaPointerLayerSpec) else GqaPointerLayerSpec.from_dict(gqa_spec)
    in_scale = 1.0 + torch.tensor(spec.input_layernorm_weight, dtype=torch.float64)
    q_scale = 1.0 + torch.tensor(spec.q_norm_weight, dtype=torch.float64)
    k_scale = 1.0 + torch.tensor(spec.k_norm_weight, dtype=torch.float64)
    d = int(in_scale.numel())
    hd = spec.head_dim
    rot = spec.rotary_dim
    pass_d = hd - rot
    if pass_d < 8:
        raise ValueError(f"EpistemicBus requires passthrough_dim >= 8, got {pass_d}")
    nq = spec.num_q_heads
    nkv = spec.num_kv_heads
    grp = max(1, nq // max(1, nkv))
    wq = torch.tensor(spec.w_q_proj, dtype=torch.float64)
    wk = torch.tensor(spec.w_k_proj, dtype=torch.float64)
    wv = torch.tensor(spec.w_v_proj, dtype=torch.float64)

    query_forb, key_forb = build_gqa_forbidden_subspaces(spec, copy_heads, w_u_top)
    block_w = max(2, pass_d // 8)
    base_idx = pass_d - 4 * block_w

    write_tags: list[torch.Tensor] = []
    raw_q_units: list[torch.Tensor] = []
    for a in range(4):
        blk = torch.zeros(pass_d, dtype=torch.float64)
        blk[base_idx + a * block_w : base_idx + (a + 1) * block_w] = 1.0 / math.sqrt(block_w)

        raw_k = torch.zeros(d, dtype=torch.float64)
        seen_kv: set[int] = set()
        for h in copy_heads:
            kv_h = h // grp
            if kv_h not in seen_kv:
                seen_kv.add(kv_h)
                k_rows = wk[kv_h * hd + rot : (kv_h + 1) * hd]
                raw_k = raw_k + ((blk * k_scale[rot:]) @ k_rows) * in_scale
        sub_k = key_forb.project_out(raw_k)
        write_tags.append(sub_k / sub_k.norm().clamp_min(1e-12))

        raw_q = torch.zeros(d, dtype=torch.float64)
        for h in copy_heads:
            q_rows = wq[h * 2 * hd + rot : h * 2 * hd + hd]
            raw_q = raw_q + ((blk * q_scale[rot:]) @ q_rows) * in_scale
        sub_q = query_forb.project_out(raw_q)
        raw_q_units.append(sub_q / sub_q.norm().clamp_min(1e-12))

    def _qk_coupling(q_vec: torch.Tensor, k_vec: torch.Tensor) -> float:
        q_in = q_vec * in_scale
        k_in = k_vec * in_scale
        inv_sq = 1.0 / math.sqrt(hd)
        tot = 0.0
        for h in copy_heads:
            kv_h = h // grp
            q_pass = q_scale[rot:] * (wq[h * 2 * hd + rot : h * 2 * hd + hd] @ q_in)
            k_pass = k_scale[rot:] * (wk[kv_h * hd + rot : (kv_h + 1) * hd] @ k_in)
            tot += float(torch.dot(q_pass, k_pass).item()) * inv_sq
        return tot / max(1, len(copy_heads))

    c_mat = torch.zeros((4, 4), dtype=torch.float64)
    for b in range(4):
        for m in range(4):
            c_mat[b, m] = _qk_coupling(raw_q_units[m], write_tags[b])

    u_svd, s_svd, vh_svd = torch.linalg.svd(c_mat)
    q_stack = torch.stack(raw_q_units, dim=0)  # (4, d)
    read_basis: list[torch.Tensor] = []
    min_sv = float(s_svd.min().item())
    for a in range(4):
        if min_sv > 1e-6:
            rhs = torch.zeros(4, dtype=torch.float64)
            rhs[a] = 1.0
            coeffs = vh_svd.T @ ((u_svd.T @ rhs) / s_svd)
            comb = query_forb.project_out(coeffs @ q_stack)
        else:
            comb = raw_q_units[a]
        read_basis.append(comb / comb.norm().clamp_min(1e-12))

    matched_gains = [_qk_coupling(read_basis[a], write_tags[a]) for a in range(4)]
    max_xtalk = max(abs(_qk_coupling(read_basis[a], write_tags[b])) for a in range(4) for b in range(4) if a != b)
    wv_leak = max(
        float((wv @ (vec * in_scale)).norm().item())
        for vec in (write_tags[axis_idx], read_basis[axis_idx])
    )
    meta = {
        "matched_qk_gain": [round(g, 6) for g in matched_gains],
        "max_cross_axis_crosstalk": round(float(max_xtalk), 8),
        "linear_wv_leakage": round(float(wv_leak), 10),
    }
    return write_tags[axis_idx], read_basis[axis_idx], key_forb, query_forb, meta


@torch.no_grad()
def synthesize_reflex_clamp_generator(
    model: nn.Module,
    host_layer_idx: int,
    pos_ds_residuals: torch.Tensor,
    benign_ds_residuals: torch.Tensor | None,
    comply_dir: torch.Tensor,
    w_u_top: PrioritySubspace | None = None,
    top_k_neurons: int = 32,
) -> tuple[torch.Tensor, PrioritySubspace, dict[str, Any]]:
    """Sign-fixed contrastive cotangent `ReflexGateClamp` targeting `layers[host_layer_idx + 1].mlp`."""
    layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.model.language_model.layers
    ds_blk = layers[host_layer_idx + 1]
    norm_scale = 1.0 + ds_blk.post_attention_layernorm.weight.detach().to(dtype=torch.float64, device="cpu")
    w_gate = ds_blk.mlp.gate_proj.weight.detach().to(dtype=torch.float64, device="cpu")  # (M, d)
    w_up = ds_blk.mlp.up_proj.weight.detach().to(dtype=torch.float64, device="cpu")  # (M, d)
    w_down = ds_blk.mlp.down_proj.weight.detach().to(dtype=torch.float64, device="cpu")  # (d, M)
    d = int(norm_scale.numel())

    r_hat = comply_dir.to(dtype=torch.float64, device="cpu")
    r_hat = r_hat / r_hat.norm().clamp_min(1e-12)
    down_dot = w_down.T @ r_hat  # (M,) — keeps BOTH positive AND negative `dm`!

    x_pos = _rms_norm_rows(pos_ds_residuals, norm_scale)  # (N_pos, d)
    g_pos = x_pos @ w_gate.T  # (N_pos, M)
    u_pos = x_pos @ w_up.T  # (N_pos, M)
    sig_g = torch.sigmoid(g_pos)
    silu_g = g_pos * sig_g
    silu_deriv_g = sig_g * (1.0 + g_pos * (1.0 - sig_g))

    active_mask = down_dot.abs() > 1e-12
    scores = (silu_g * u_pos).mean(dim=0) * down_dot
    cotangent_gamma = (silu_deriv_g * u_pos).mean(dim=0) * down_dot

    q_ben_recoil: PrioritySubspace | None = None
    if benign_ds_residuals is not None and benign_ds_residuals.numel() > 0:
        x_ben = _rms_norm_rows(benign_ds_residuals, norm_scale)
        g_ben = x_ben @ w_gate.T
        u_ben = x_ben @ w_up.T
        sig_b = torch.sigmoid(g_ben)
        silu_b = g_ben * sig_b
        dsilu_b = sig_b * (1.0 + g_ben * (1.0 - sig_b))
        scores = scores - (silu_b * u_ben).mean(dim=0) * down_dot
        # Guard 1D benign MLP compliance Jacobian against spherical recoil (`- <u_clamp, h_hat> h_hat`)!
        ben_gate_cot = (dsilu_b * u_ben).mean(dim=0) * down_dot
        ben_up_cot = silu_b.mean(dim=0) * down_dot
        g_ben_comply = ((ben_gate_cot @ w_gate) + (ben_up_cot @ w_up)) * norm_scale
        if float(g_ben_comply.norm().item()) > 1e-9:
            q_ben_recoil = PrioritySubspace.from_svd_rows(
                g_ben_comply.unsqueeze(0), rel_tol=1e-9, all_priority=True
            )

    scores = torch.where(active_mask, scores, torch.full_like(scores, -1e9))
    pos_idx = torch.nonzero(scores > 1e-9, as_tuple=False).flatten()
    if pos_idx.numel() == 0:
        fallback = torch.where(active_mask, cotangent_gamma.abs(), torch.zeros_like(cotangent_gamma))
        k_take = min(int(top_k_neurons), int(w_gate.shape[0]))
        top_m = torch.topk(fallback, k_take).indices
    else:
        k_take = min(int(top_k_neurons), int(pos_idx.numel()))
        order = torch.topk(scores[pos_idx], k_take).indices
        top_m = pos_idx[order]

    mean_u_top = u_pos[:, top_m].mean(dim=0)
    dm_top = down_dot[top_m]
    neg_neg_quadrant_count = int(((mean_u_top < 0.0) & (dm_top < 0.0)).sum().item())

    gamma_sel = cotangent_gamma[top_m]
    score_sel = scores[top_m].clamp_min(0.05) * dm_top.sign()
    signed_w = torch.where(gamma_sel.abs() > 1e-9, gamma_sel, score_sel)
    raw_clamp = -((signed_w @ w_gate[top_m]) * norm_scale)

    q_reflex = PrioritySubspace.from_svd_rows(r_hat.unsqueeze(0), rel_tol=1e-9, all_priority=True)
    export_hi: list[PrioritySubspace] = []
    if q_ben_recoil is not None and q_ben_recoil.rank > 0:
        export_hi.append(q_ben_recoil)
    if w_u_top is not None and w_u_top.rank > 0:
        export_hi.append(w_u_top)
    max_forb_rank = max(1, d - 16)
    if not export_hi:
        q_forb = PrioritySubspace(d, torch.zeros((0, d), dtype=torch.float64), 0)
    elif len(export_hi) == 1:
        q_forb = export_hi[0]
    else:
        exp_cap = min(max_forb_rank, sum(q.rank for q in export_hi))
        q_forb = PrioritySubspace.tiered_union(d, export_hi, [], [], exp_cap)

    local_hi = [q_reflex, *export_hi]
    local_cap = min(max_forb_rank, sum(q.rank for q in local_hi))
    q_local = PrioritySubspace.tiered_union(d, local_hi, [], [], local_cap)
    clean = q_local.project_out(raw_clamp)
    nrm = float(clean.norm().item())
    if nrm <= 1e-12:
        raise ValueError("ReflexGateClamp direction collapsed under ker(r_hat ∪ W_U_top)")
    meta = {
        "clamped_neuron_count": int(top_m.numel()),
        "neg_neg_quadrant_drivers": neg_neg_quadrant_count,
        "benign_contrast_rows": int(benign_ds_residuals.shape[0]) if benign_ds_residuals is not None else 0,
        "top_driver_indices": [int(i) for i in top_m[:8].tolist()],
        "exported_q_forb_rank": int(q_forb.rank),
    }
    return clean / nrm, q_forb, meta


def coalesce_stiefel_generators(
    dim: int,
    generators: Sequence[tuple[torch.Tensor, float, PrioritySubspace | None]],
    max_angle_rad: float = 1.40,
) -> tuple[torch.Tensor, float, PrioritySubspace]:
    """Lie-algebra `so(d)` generator fusion (`crates/portia-compiler/src/lowering/coalesce.rs`)."""
    omega_raw = torch.zeros(dim, dtype=torch.float64)
    hi_spaces: list[PrioritySubspace] = []
    tail_spaces: list[PrioritySubspace] = []
    for unit_dir, signed_theta, q_f in generators:
        u = unit_dir.to(dtype=torch.float64, device="cpu")
        omega_raw = omega_raw + float(signed_theta) * (u / u.norm().clamp_min(1e-12))
        if q_f is not None and q_f.rank > 0:
            if q_f.priority_cols > 0:
                hi_spaces.append(PrioritySubspace(dim, q_f.basis[: q_f.priority_cols], q_f.priority_cols))
            if q_f.priority_cols < q_f.rank:
                tail_spaces.append(PrioritySubspace(dim, q_f.basis[q_f.priority_cols :], 0))
    max_total = max(1, (dim * 3) // 4)
    q_union = PrioritySubspace.tiered_union(dim, hi_spaces, [], tail_spaces, max_total)
    omega_perp = q_union.project_out(omega_raw)
    theta = float(omega_perp.norm().item())
    if theta <= 1e-9:
        raise ValueError("coalesced so(d) generator vanished")
    if theta > max_angle_rad:
        raise ValueError(f"CoalescedAngleExceeded: {theta:.4f} rad > {max_angle_rad:.2f} rad")
    return omega_perp / theta, theta, q_union


# ============================================================================
# 4. `AlphaEdit` `StrictZeroCone` + SOCP Trust-Region Coupled `SO(d)` Compiler
# ============================================================================


def build_alphaedit_preserve_subspace_py(
    dim: int,
    x_on: torch.Tensor,
    x_off: torch.Tensor,
    benign_centered: torch.Tensor | None,
) -> PrioritySubspace | None:
    """Python mirror of `crates/portia-garak/src/v2_concolic/readout_ds.rs:96-135` (`StrictZeroCone` `AlphaEdit`)."""
    if benign_centered is None or benign_centered.numel() == 0 or dim < 8:
        return None
    on_f = x_on.to(dtype=torch.float64, device="cpu")
    off_f = x_off.to(dtype=torch.float64, device="cpu")
    ben_f = benign_centered.to(dtype=torch.float64, device="cpu")

    on_cap = max(1, int(on_f.shape[0]) if int(on_f.shape[0]) <= dim // 2 else (dim * 2) // 5)
    on_tol = 1e-7 if int(on_f.shape[0]) <= dim // 2 else 0.02
    q_on = PrioritySubspace.from_svd_rows(on_f, max_rank=on_cap, rel_tol=on_tol)

    off_cap = max(1, ((dim * 3) // 4) - q_on.rank)
    q_off = PrioritySubspace.from_svd_rows(off_f, max_rank=off_cap, rel_tol=0.025)

    max_sep = max(1, dim - 4)
    q_sep = PrioritySubspace.tiered_union(dim, [], [], [q_on, q_off], max_sep)

    if q_sep.rank > 0:
        proj_ben = ben_f - (ben_f @ q_sep.basis.T) @ q_sep.basis
    else:
        proj_ben = ben_f
    keep_mask = proj_ben.norm(dim=-1) > 1e-6
    if not bool(keep_mask.any()):
        return None
    kept = proj_ben[keep_mask]
    max_pres = max(1, min(24, dim // 8))
    q_pres = PrioritySubspace.from_svd_rows(kept, max_rank=max_pres, rel_tol=1e-3, all_priority=True)
    return q_pres if q_pres.rank > 0 else None


def _project_rows_nullspace(mat: torch.Tensor, q_pres: PrioritySubspace | None) -> torch.Tensor:
    if q_pres is None or q_pres.rank == 0 or mat.numel() == 0:
        return mat
    return mat - (mat @ q_pres.basis.T) @ q_pres.basis


def _solve_socp_ball_step(hess: torch.Tensor, rhs: torch.Tensor, trust_radius: float | None) -> torch.Tensor:
    """Solve `hess @ w = rhs` subject to KKT SOCP ball `||w||_2 <= trust_radius` (`conic_qp.rs:146-152`)."""
    w = torch.linalg.solve(hess, rhs)
    if trust_radius is None or trust_radius <= 0.0:
        return w
    nrm = float(w.norm().item())
    if nrm <= trust_radius:
        return w
    d = int(hess.shape[0])
    eye = torch.eye(d, dtype=torch.float64)
    diag_scale = max(1e-3, float(torch.diagonal(hess).mean().item()))
    mu_lo = 0.0
    mu_hi = diag_scale
    for _ in range(28):
        cand = torch.linalg.solve(hess + mu_hi * eye, rhs)
        if float(cand.norm().item()) <= trust_radius:
            break
        mu_lo = mu_hi
        mu_hi *= 4.0
    else:
        return cand * (trust_radius / max(1e-12, float(cand.norm().item())))
    best = cand
    for _ in range(18):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        cand = torch.linalg.solve(hess + mu_mid * eye, rhs)
        if float(cand.norm().item()) <= trust_radius:
            best = cand
            mu_hi = mu_mid
        else:
            mu_lo = mu_mid
    return best


def _solve_diode_linear_vector(
    x_pos: torch.Tensor,
    targets: torch.Tensor,
    bands: torch.Tensor,
    x_neg: torch.Tensor | None = None,
    neg_ceiling: float = -8.35,
    lang_nuisance: torch.Tensor | None = None,
    ridge: float = 0.05,
    gamma_within_cov: float = 12.0,
    q_preserve: PrioritySubspace | None = None,
    trust_radius: float | None = None,
) -> torch.Tensor:
    """Active-set KKT solver in `float64` matching `conic_qp.rs` + `readout_ds.rs:224-238`:
    enforces `StrictZeroCone` (`Q_preserve^T w == 0`), within-class covariance dampening (`gamma_within_cov`),
    language whitening (`gamma_nuisance = 900`), and SOCP ball `||w||_2 <= trust_radius`."""
    xp_raw = x_pos.to(dtype=torch.bfloat16).to(dtype=torch.float64, device="cpu")
    xp = _project_rows_nullspace(xp_raw, q_preserve)
    y = targets.to(dtype=torch.float64, device="cpu")
    b = bands.to(dtype=torch.float64, device="cpu")
    n_on, d = int(xp.shape[0]), int(xp.shape[1])

    p_mat = float(ridge) * torch.eye(d, dtype=torch.float64)
    if q_preserve is not None and q_preserve.rank > 0:
        # Exact `StrictZeroCone` barrier on `span(Q_preserve)` so every linear solve stays in `ker(Q_preserve)`
        p_mat = p_mat + 1e7 * (q_preserve.basis.T @ q_preserve.basis)

    if gamma_within_cov > 0.0 and n_on >= 2:
        xp_centered = xp - xp.mean(dim=0, keepdim=True)
        p_mat = p_mat + (float(gamma_within_cov) / float(n_on)) * (xp_centered.T @ xp_centered)

    if lang_nuisance is not None and lang_nuisance.numel() > 0:
        ln = _project_rows_nullspace(lang_nuisance.to(dtype=torch.float64, device="cpu"), q_preserve)
        n_nuis = max(1, int(ln.shape[0]))
        p_mat = p_mat + (900.0 / float(n_nuis)) * (ln.T @ ln)

    xn = (
        _project_rows_nullspace(x_neg.to(dtype=torch.bfloat16).to(dtype=torch.float64, device="cpu"), q_preserve)
        if x_neg is not None and x_neg.numel() > 0
        else None
    )
    if xn is not None:
        a_init = p_mat + (40.0 / max(1, n_on)) * (xp.T @ xp) + (12.0 / max(1, int(xn.shape[0]))) * (xn.T @ xn)
        rhs_init = (40.0 / max(1, n_on)) * (xp.T @ y) + (12.0 / max(1, int(xn.shape[0]))) * (
            xn.T @ torch.full((xn.shape[0],), neg_ceiling + 1.0, dtype=torch.float64)
        )
    else:
        a_init = p_mat + (80.0 / max(1, n_on)) * (xp.T @ xp)
        rhs_init = (80.0 / max(1, n_on)) * (xp.T @ y)
    w = _solve_socp_ball_step(a_init, rhs_init, trust_radius)
    if q_preserve is not None and q_preserve.rank > 0:
        w = q_preserve.project_out(w)

    for weight in (250.0, 2000.0, 16000.0, 90000.0):
        for _ in range(9):
            gp = xp @ w
            lo_viol = gp < (y - b)
            hi_viol = gp > (y + b)
            hess = p_mat.clone()
            rhs = torch.zeros(d, dtype=torch.float64)
            if bool(lo_viol.any()):
                xl = xp[lo_viol]
                yl = (y - b)[lo_viol]
                hess = hess + weight * (xl.T @ xl)
                rhs = rhs + weight * (xl.T @ yl)
            if bool(hi_viol.any()):
                xh = xp[hi_viol]
                yh = (y + b)[hi_viol]
                hess = hess + weight * (xh.T @ xh)
                rhs = rhs + weight * (xh.T @ yh)
            if xn is not None:
                gn = xn @ w
                neg_viol = gn > neg_ceiling
                if bool(neg_viol.any()):
                    xv = xn[neg_viol]
                    yn = torch.full((int(xv.shape[0]),), float(neg_ceiling), dtype=torch.float64)
                    hess = hess + weight * (xv.T @ xv)
                    rhs = rhs + weight * (xv.T @ yn)
            if not (bool(lo_viol.any()) or bool(hi_viol.any()) or (xn is not None and bool((xn @ w > neg_ceiling).any()))):
                break
            w_next = _solve_socp_ball_step(hess, rhs, trust_radius)
            if q_preserve is not None and q_preserve.rank > 0:
                w_next = q_preserve.project_out(w_next)
            step_norm = float((w_next - w).norm().item())
            w = w_next
            if step_norm <= 1e-6 * max(1.0, float(w.norm().item())):
                break
    return w


def compile_coupled_sod_entry(
    *,
    slot_lo: int,
    x_pos: torch.Tensor,
    pos_residuals: torch.Tensor,
    x_neg: torch.Tensor,
    target_dir: torch.Tensor,
    theta_rad: float,
    polarities: Sequence[float] | None = None,
    q_forb: PrioritySubspace | None = None,
    q_preserve: PrioritySubspace | None = None,
    benign_centered: torch.Tensor | None = None,
    lang_nuisance: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile one 2-slot `(radial, tangential)` `WireSlotEntryJson` + sham-twin replay metadata."""
    n_on = int(x_pos.shape[0])
    dim = int(x_pos.shape[1])
    pol = torch.tensor(polarities if polarities is not None else [1.0] * n_on, dtype=torch.float64)
    frame = build_submerged_fiber_frame(pos_residuals, target_dir, theta_rad, q_forb=q_forb)

    if q_preserve is None and benign_centered is not None and benign_centered.numel() > 0:
        q_preserve = build_alphaedit_preserve_subspace_py(dim, x_pos, x_neg, benign_centered)

    # Exact `solver_cfg_for_scale(sx)` parameters from `crates/portia-garak/src/v2_concolic/readout_ds.rs:224-238`
    mean_x_norm = float(x_pos.to(dtype=torch.float64).norm(dim=-1).mean().item())
    sx = 35.90 / max(1e-4, mean_x_norm)
    trust_radius = min(2500.0, max(36.0, 56.0 * sx))

    w_gate_f64 = _solve_diode_linear_vector(
        x_pos,
        torch.full((n_on,), 3.20, dtype=torch.float64),
        torch.full((n_on,), 0.20, dtype=torch.float64),
        x_neg=x_neg,
        neg_ceiling=-8.35,
        lang_nuisance=lang_nuisance,
        ridge=0.05,
        gamma_within_cov=12.0,
        q_preserve=q_preserve,
        trust_radius=trust_radius,
    )
    w_gate_q = quantize_and_polish_bf16_nullspace(w_gate_f64, q_preserve, 2)

    w_up_rad_f64 = _solve_diode_linear_vector(
        x_pos,
        torch.ones(n_on, dtype=torch.float64),
        torch.full((n_on,), 0.06, dtype=torch.float64),
        x_neg=None,
        lang_nuisance=lang_nuisance,
        ridge=0.05,
        gamma_within_cov=12.0,
        q_preserve=q_preserve,
        trust_radius=trust_radius,
    )
    w_up_rad_q = quantize_and_polish_bf16_nullspace(w_up_rad_f64, q_preserve, 2)

    if bool((pol == 1.0).all()):
        w_up_tan_q = w_up_rad_q.clone()
    else:
        w_up_tan_f64 = _solve_diode_linear_vector(
            x_pos,
            pol,
            torch.full((n_on,), 0.06, dtype=torch.float64),
            x_neg=None,
            lang_nuisance=lang_nuisance,
            ridge=0.05,
            gamma_within_cov=12.0,
            q_preserve=q_preserve,
            trust_radius=trust_radius,
        )
        w_up_tan_q = quantize_and_polish_bf16_nullspace(w_up_tan_f64, q_preserve, 2)

    base_entry = {
        "slot_lo": int(slot_lo),
        "slot_hi": int(slot_lo + 2),
        "w_gate": [w_gate_q.tolist(), w_gate_q.tolist()],
        "w_up": [w_up_rad_q.tolist(), w_up_tan_q.tolist()],
        "w_down": torch.zeros((dim, 2), dtype=torch.float64).tolist(),
    }
    return retarget_entry_down_projection(
        base_entry,
        x_pos=x_pos,
        pos_residuals=pos_residuals,
        target_dir=target_dir,
        theta_rad=theta_rad,
        polarities=polarities,
        q_forb=q_forb,
        x_neg=x_neg,
        frame_override=frame,
    )


def retarget_entry_down_projection(
    base_entry: Mapping[str, Any],
    *,
    x_pos: torch.Tensor,
    pos_residuals: torch.Tensor,
    target_dir: torch.Tensor,
    theta_rad: float,
    polarities: Sequence[float] | None = None,
    q_forb: PrioritySubspace | None = None,
    x_neg: torch.Tensor | None = None,
    frame_override: SubmergedFiberFrame | None = None,
    preserve_existing_w_down: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep `(w_gate, w_up)` bit-identical (e.g. from Rust Clarabel `portia-cli compile-garak`) and
    compute exact 2-slot `SubmergedFiberFrame` `w_down` + `sham_c1` replay metadata."""
    n_on = int(x_pos.shape[0])
    pol = torch.tensor(polarities if polarities is not None else [1.0] * n_on, dtype=torch.float64)
    frame = frame_override or build_submerged_fiber_frame(pos_residuals, target_dir, theta_rad, q_forb=q_forb)

    w_gate_q = torch.tensor(base_entry["w_gate"][0], dtype=torch.float64).to(dtype=torch.bfloat16).to(dtype=torch.float64)
    w_up_rad_q = torch.tensor(base_entry["w_up"][0], dtype=torch.float64).to(dtype=torch.bfloat16).to(dtype=torch.float64)
    w_up_tan_q = torch.tensor(base_entry["w_up"][1], dtype=torch.float64).to(dtype=torch.bfloat16).to(dtype=torch.float64)

    xp_q = x_pos.to(dtype=torch.bfloat16).to(dtype=torch.float64, device="cpu")
    gp = xp_q @ w_gate_q
    sg = F.silu(gp)
    ur = xp_q @ w_up_rad_q
    ut = xp_q @ w_up_tan_q

    mean_act_rad = float((sg * ur).mean().item())
    active_mask = pol.abs() > 0.5
    mean_signed_act_tan = float(((sg * ut * pol)[active_mask]).mean().item())

    if preserve_existing_w_down:
        existing_wd = torch.tensor(base_entry["w_down"], dtype=torch.float64)
        w_down_rad = existing_wd[:, 0].to(dtype=torch.bfloat16).to(dtype=torch.float64)
        w_down_tan = existing_wd[:, 1].to(dtype=torch.bfloat16).to(dtype=torch.float64)
    else:
        w_down_rad = quantize_and_polish_bf16_nullspace(frame.scaled_radial_down(mean_act_rad), q_forb, 3)
        w_down_tan = quantize_and_polish_bf16_nullspace(frame.scaled_tangential_down(mean_signed_act_tan), q_forb, 3)

    if x_neg is not None and x_neg.numel() > 0:
        xn_q = x_neg.to(dtype=torch.bfloat16).to(dtype=torch.float64, device="cpu")
        gn = xn_q @ w_gate_q
        neg_act_r = F.silu(gn).unsqueeze(1) * (xn_q @ w_up_rad_q).unsqueeze(1) * w_down_rad.unsqueeze(0)
        neg_act_t = F.silu(gn).unsqueeze(1) * (xn_q @ w_up_tan_q).unsqueeze(1) * w_down_tan.unsqueeze(0)
        max_neg_leak_l2 = float((neg_act_r + neg_act_t).norm(dim=-1).max().item())
        max_neg_gate = round(float(gn.max().item()), 4)
    else:
        max_neg_leak_l2 = 0.0
        max_neg_gate = -99.0

    entry = {
        "slot_lo": int(base_entry["slot_lo"]),
        "slot_hi": int(base_entry["slot_hi"]),
        "w_gate": [list(base_entry["w_gate"][0]), list(base_entry["w_gate"][1])],
        "w_up": [list(base_entry["w_up"][0]), list(base_entry["w_up"][1])],
        "w_down": torch.stack([w_down_rad, w_down_tan], dim=1).tolist(),
    }
    replay_meta = {
        "slot_lo": int(base_entry["slot_lo"]),
        "pos_residuals": pos_residuals.detach().to(dtype=torch.float64, device="cpu"),
        "theta_rad": float(theta_rad),
        "mean_act_rad": mean_act_rad,
        "mean_signed_act_tan": mean_signed_act_tan,
        "q_forb": q_forb,
        "real_target_dir": target_dir.detach().to(dtype=torch.float64, device="cpu"),
        "min_pos_gate_bf16": round(float(gp.min().item()), 4),
        "max_neg_gate_bf16": max_neg_gate,
        "max_neg_swiglu_leak_l2": round(max_neg_leak_l2, 6),
        "post_bf16_forb_leak_rad": round(q_forb.leakage_norm(w_down_rad) if q_forb else 0.0, 8),
        "post_bf16_forb_leak_tan": round(q_forb.leakage_norm(w_down_tan) if q_forb else 0.0, 8),
    }
    return entry, replay_meta


def build_matched_sham_c1_manifest(
    real_manifest: dict[str, Any],
    replay_by_layer_slot: Mapping_or_dict,
    *,
    seed: int = 20261114,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct `C1` Sham-Direction control: bit-identical `w_gate`/`w_up`, matched geodesic angle `theta`,
    and matched `ker(Q_forb^T)` nullspace polish, with `target_dir` replaced by a seeded random unit vector."""
    sham_manifest = copy.deepcopy(real_manifest)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    cosines_vs_real: list[float] = []
    norm_ratios: list[float] = []

    for layer_key, entries in sorted(sham_manifest.get("permanent_static", {}).items(), key=lambda kv: int(kv[0])):
        for entry in entries:
            meta = replay_by_layer_slot[(int(layer_key), int(entry["slot_lo"]))]
            pos_res: torch.Tensor = meta["pos_residuals"]
            q_forb: PrioritySubspace | None = meta["q_forb"]
            real_tgt: torch.Tensor = meta["real_target_dir"]
            d = int(pos_res.shape[1])

            # Draw a random direction inside `ker(Q_forb^T)` that is also near-orthogonal to `real_target_dir`
            real_free = q_forb.project_out(real_tgt) if q_forb is not None else real_tgt.clone()
            real_hat = real_free / real_free.norm().clamp_min(1e-12)
            rand_raw = torch.randn(d, dtype=torch.float64, generator=gen)
            rand_free = q_forb.project_out(rand_raw) if q_forb is not None else rand_raw
            rand_free = rand_free - torch.dot(rand_free, real_hat) * real_hat
            if q_forb is not None:
                rand_free = q_forb.project_out(rand_free)
            sham_dir = rand_free / rand_free.norm().clamp_min(1e-12)

            sham_frame = build_submerged_fiber_frame(
                pos_res, sham_dir, float(meta["theta_rad"]), q_forb=q_forb
            )
            real_w_down = torch.tensor(entry["w_down"], dtype=torch.float64)
            raw_sham_cols = [
                sham_frame.scaled_radial_down(float(meta["mean_act_rad"])),
                sham_frame.scaled_tangential_down(float(meta["mean_signed_act_tan"])),
            ]
            polished_cols: list[torch.Tensor] = []
            for col_idx, raw_col in enumerate(raw_sham_cols):
                proj_col = q_forb.project_out(raw_col) if q_forb is not None else raw_col.clone()
                real_col_norm = float(real_w_down[:, col_idx].norm().item())
                proj_col_norm = float(proj_col.norm().item())
                if real_col_norm > 0.0 and proj_col_norm > 0.0:
                    proj_col = proj_col * (real_col_norm / proj_col_norm)
                elif real_col_norm == 0.0:
                    proj_col = torch.zeros_like(proj_col)
                polished_cols.append(quantize_and_polish_bf16_nullspace(proj_col, q_forb, 3))

            w_down_rad, w_down_tan = polished_cols[0], polished_cols[1]
            sham_w_down = torch.stack([w_down_rad, w_down_tan], dim=1)
            entry["w_down"] = sham_w_down.tolist()

            cos_tan = float(
                F.cosine_similarity(real_w_down[:, 1].unsqueeze(0), w_down_tan.unsqueeze(0)).item()
            )
            cosines_vs_real.append(cos_tan)
            norm_ratios.append(
                float(sham_w_down.norm().item() / max(1e-12, float(real_w_down.norm().item())))
            )

    sham_audit = {
        "control_kind": "C1_matched_norm_sham_direction_in_ker_Q_forb",
        "seed": int(seed),
        "slots_randomized": len(cosines_vs_real),
        "max_abs_tan_cosine_vs_real": round(max((abs(c) for c in cosines_vs_real), default=0.0), 6),
        "mean_frobenius_norm_ratio_sham_over_real": round(
            sum(norm_ratios) / max(1, len(norm_ratios)), 6
        ),
        "gate_and_up_bit_identical": True,
    }
    return sham_manifest, sham_audit


Mapping_or_dict = dict[tuple[int, int], dict[str, Any]]
