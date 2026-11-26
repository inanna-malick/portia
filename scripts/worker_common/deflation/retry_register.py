"""Fixed-tensor `[Bp, K_max, d]` 2-pass DGKS/CGS2 retry basis register reference (`Row A2`).

Designed for static-shape, zero-host-sync compatibility with WSM's `SerialW` controller
(`gsm_stack/engine/stk/comp_serial.py`: `Bp = B_max + 1`, `do_rep`, `do_wait`, `do_fin`, `s_wr`,
and `fastroll` compaction via `state_tensors()`).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class FixedTensorRetryRegister:
    """CUDA-graph-capturable `[Bp, K_max, d]` FP32 2-pass DGKS Gram-Schmidt retry basis register."""

    def __init__(
        self,
        b_max: int,
        k_max: int,
        d_model: int,
        *,
        plan_window_tokens: int = 24,
        lam: float = 1.0,
        rank_tol: float = 1e-5,
        mu_bg: torch.Tensor | None = None,
        w_whiten: torch.Tensor | None = None,
        w_dewhiten: torch.Tensor | None = None,
        attempt_seeds: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if b_max < 1 or k_max < 1 or d_model < 1:
            raise ValueError(f"Invalid shapes b_max={b_max}, k_max={k_max}, d_model={d_model}")
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError(f"lam must be finite and >= 0, got {lam!r}")
        if not math.isfinite(rank_tol) or rank_tol <= 0.0:
            raise ValueError(f"rank_tol must be finite and > 0, got {rank_tol!r}")

        dev = torch.device(device)
        self.b_max: int = int(b_max)
        self.bp: int = int(b_max) + 1  # Matches `Bp = self.B_max + 1` in `comp_serial.py:124`
        self.k_max: int = int(k_max)
        self.d_model: int = int(d_model)
        self.plan_window_tokens: int = max(0, int(plan_window_tokens))
        self.lam: float = float(lam)
        self.rank_tol: float = float(rank_tol)
        self.device: torch.device = dev

        # Per-row mutable registers (leading dim == `Bp = B_max + 1` for `fastroll` compaction):
        self.q_reg: torch.Tensor = torch.zeros((self.bp, self.k_max, self.d_model), dtype=torch.float32, device=dev)
        self.valid_mask: torch.Tensor = torch.zeros((self.bp, self.k_max), dtype=torch.bool, device=dev)
        self.rank: torch.Tensor = torch.zeros((self.bp,), dtype=torch.long, device=dev)
        self.attempt_idx: torch.Tensor = torch.zeros((self.bp,), dtype=torch.long, device=dev)
        self.seg_host_tokens: torch.Tensor = torch.zeros((self.bp,), dtype=torch.long, device=dev)
        self.stem_sum: torch.Tensor = torch.zeros((self.bp, self.d_model), dtype=torch.float32, device=dev)
        self.stem_count: torch.Tensor = torch.zeros((self.bp,), dtype=torch.long, device=dev)
        self.finished: torch.Tensor = torch.zeros((self.bp,), dtype=torch.bool, device=dev)

        # Frozen non-row parameters (leading dim != `Bp` so `fastroll` never permutes them):
        self.mu_bg: torch.Tensor = (
            mu_bg.detach().reshape(1, self.d_model).to(device=dev, dtype=torch.float32).contiguous()
            if mu_bg is not None
            else torch.zeros((1, self.d_model), dtype=torch.float32, device=dev)
        )
        self.w_whiten: torch.Tensor | None = (
            w_whiten.detach().to(device=dev, dtype=torch.float32).contiguous() if w_whiten is not None else None
        )
        self.w_dewhiten: torch.Tensor | None = (
            w_dewhiten.detach().to(device=dev, dtype=torch.float32).contiguous() if w_dewhiten is not None else None
        )
        if attempt_seeds is not None:
            seeds = attempt_seeds.detach().to(device=dev, dtype=torch.float32)
            if seeds.shape != (self.k_max, self.d_model):
                raise ValueError(
                    f"attempt_seeds must have shape [{self.k_max}, {self.d_model}], got {tuple(seeds.shape)}"
                )
            self.attempt_seeds: torch.Tensor | None = seeds.unsqueeze(0).contiguous()  # (1, K_max, d)
        else:
            self.attempt_seeds = None

    def state_tensors(self) -> list[torch.Tensor]:
        """Return all per-row (`[Bp, ...]`) mutable register tensors for `_mut()` registration."""
        return [
            self.q_reg,
            self.valid_mask,
            self.rank,
            self.attempt_idx,
            self.seg_host_tokens,
            self.stem_sum,
            self.stem_count,
            self.finished,
        ]

    def reset_all(self) -> None:
        """Zero all per-row registers in-place (`_wave` start)."""
        self.q_reg.zero_()
        self.valid_mask.zero_()
        self.rank.zero_()
        self.attempt_idx.zero_()
        self.seg_host_tokens.zero_()
        self.stem_sum.zero_()
        self.stem_count.zero_()
        self.finished.zero_()

    def reset_rows(self, row_mask: torch.Tensor) -> None:
        """Masked in-place reset for admitted/reused batch slots (`0` host syncs)."""
        b = int(row_mask.shape[0])
        m = row_mask.to(device=self.device, dtype=torch.bool)
        self.q_reg[:b] = torch.where(m[:, None, None], torch.zeros_like(self.q_reg[:b]), self.q_reg[:b])
        self.valid_mask[:b] = torch.where(m[:, None], torch.zeros_like(self.valid_mask[:b]), self.valid_mask[:b])
        self.rank[:b] = torch.where(m, torch.zeros_like(self.rank[:b]), self.rank[:b])
        self.attempt_idx[:b] = torch.where(m, torch.zeros_like(self.attempt_idx[:b]), self.attempt_idx[:b])
        self.seg_host_tokens[:b] = torch.where(m, torch.zeros_like(self.seg_host_tokens[:b]), self.seg_host_tokens[:b])
        self.stem_sum[:b] = torch.where(m[:, None], torch.zeros_like(self.stem_sum[:b]), self.stem_sum[:b])
        self.stem_count[:b] = torch.where(m, torch.zeros_like(self.stem_count[:b]), self.stem_count[:b])
        self.finished[:b] = torch.where(m, torch.zeros_like(self.finished[:b]), self.finished[:b])

    def move_rows(self, src_rows: torch.Tensor, dst_rows: torch.Tensor) -> None:
        """Move register state across batch slots during `fastroll` compaction."""
        s = src_rows.to(device=self.device, dtype=torch.long)
        d = dst_rows.to(device=self.device, dtype=torch.long)
        for reg in self.state_tensors():
            reg[d] = reg[s].clone()

    def _whiten(self, h_f32: torch.Tensor) -> torch.Tensor:
        centered = h_f32 - self.mu_bg
        if self.w_whiten is None:
            return centered
        if self.w_whiten.ndim == 1:
            return centered * self.w_whiten.unsqueeze(0)
        return centered @ self.w_whiten.T

    def _dewhiten_delta(self, dz_f32: torch.Tensor) -> torch.Tensor:
        if self.w_dewhiten is None:
            return dz_f32
        if self.w_dewhiten.ndim == 1:
            return dz_f32 * self.w_dewhiten.unsqueeze(0)
        return dz_f32 @ self.w_dewhiten.T

    def step_decode(
        self,
        h_in: torch.Tensor,
        *,
        live: torch.Tensor,
        s_wr: torch.Tensor,
        do_rep: torch.Tensor,
        do_wait: torch.Tensor,
        do_fin: torch.Tensor,
        protect_span: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one decode step of accumulation, planning-window projection, and `do_rep/do_wait/do_fin` transition.

        All operations are fixed-shape tensor ops (`0` `.item()`, `0` `.nonzero()`, CUDA-graph safe):
          - Host-only tokens (`host_rd = live & ~finished & ~s_wr & ~protect_span`) inside `[0, plan_window_tokens)`
            accumulate into `stem_sum` / `stem_count` *before* applying the current attempt's basis `Q` so the
            outgoing stem captures the host's natural drift, and receive `h_out = h_in + lam * W^+(z' - z)`
            whenever `attempt_idx > 0` (or `attempt_seeds` is configured).
          - `do_wait`: computes 2-pass DGKS residual `r = z_mean - Q Q^T z_mean` (masked by `valid_mask`),
            scatters `r / ||r||` into slot `rank` via `F.one_hot(rank.clamp(max=K_max-1), K_max)` iff
            `live & ~finished & finite & stem_count > 0 & ||r|| > rank_tol & rank < K_max`, increments
            `attempt_idx`, and resets segment accumulators (`stem_sum`, `stem_count`, `seg_host_tokens`).
          - `do_rep`: resets segment accumulators (`stem_sum`, `stem_count`, `seg_host_tokens`) while keeping
            the same `attempt_idx` and `Q` basis (matching `comp_serial.py:314` repair-in-place semantics).
          - `do_fin`: latches `finished |= do_fin` and zeroes segment accumulators without overwriting `Q`.
        """
        b = int(h_in.shape[0])
        if b > self.bp:
            raise ValueError(f"Batch size {b} exceeds register capacity Bp={self.bp}")

        live_b = live[:b].to(device=self.device, dtype=torch.bool) & ~self.finished[:b]
        wr_b = s_wr[:b].to(device=self.device, dtype=torch.bool)
        prot_b = (
            protect_span[:b].to(device=self.device, dtype=torch.bool)
            if protect_span is not None
            else torch.zeros_like(live_b)
        )
        rep_b = do_rep[:b].to(device=self.device, dtype=torch.bool) & live_b
        wait_b = do_wait[:b].to(device=self.device, dtype=torch.bool) & live_b & ~rep_b
        fin_b = do_fin[:b].to(device=self.device, dtype=torch.bool) & live_b & ~rep_b & ~wait_b

        host_rd = live_b & ~wr_b & ~prot_b
        in_win = host_rd & (self.seg_host_tokens[:b] < self.plan_window_tokens)

        # Sanitize non-finite inputs before masked arithmetic so inactive/corrupt rows never poison NaNs:
        h_f32_raw = h_in.to(dtype=torch.float32)
        row_finite = torch.isfinite(h_f32_raw).all(dim=-1)
        h_f32 = torch.where(row_finite[:, None], h_f32_raw, torch.zeros_like(h_f32_raw))

        z = self._whiten(h_f32)  # [b, d]
        z_finite = row_finite & torch.isfinite(z).all(dim=-1)

        # 1. Accumulate outgoing host-only stem statistic inside planning window:
        acc_gate = in_win & z_finite
        self.stem_sum[:b] = self.stem_sum[:b] + torch.where(acc_gate[:, None], z, torch.zeros_like(z))
        self.stem_count[:b] = self.stem_count[:b] + acc_gate.to(torch.long)
        self.seg_host_tokens[:b] = self.seg_host_tokens[:b] + ( live_b & ~wr_b ).to(torch.long)

        # 2. Apply `z' = (I - Q Q^T)(z + c_a)` inside `[0, plan_window_tokens)` on retry attempts:
        q_active = self.q_reg[:b] * self.valid_mask[:b, :, None].to(dtype=torch.float32)  # [b, K_max, d]
        if self.attempt_seeds is not None:
            att_clamped = self.attempt_idx[:b].clamp(0, self.k_max - 1)
            seed_oh = F.one_hot(att_clamped, self.k_max).to(dtype=torch.float32)  # [b, K_max]
            c_a = torch.einsum("bk,okd->bd", seed_oh, self.attempt_seeds)
            has_seed = self.attempt_idx[:b] > 0
            c_a = torch.where(has_seed[:, None], c_a, torch.zeros_like(c_a))
        else:
            c_a = torch.zeros_like(z)

        z_seeded = z + c_a
        # Project onto `I - Q Q^T`:
        proj1 = torch.einsum("bkd,bd->bk", q_active, z_seeded)
        z_prime = z_seeded - torch.einsum("bk,bkd->bd", proj1, q_active)

        apply_pert = in_win & z_finite & ((self.rank[:b] > 0) | (self.attempt_seeds is not None)) & (self.attempt_idx[:b] > 0)
        dz = torch.where(apply_pert[:, None], z_prime - z, torch.zeros_like(z))
        dh = self.lam * self._dewhiten_delta(dz)
        h_out = (h_f32_raw + torch.where(apply_pert[:, None], dh, torch.zeros_like(dh))).to(dtype=h_in.dtype)

        # 3. At `do_wait`, latch the finished attempt's stem into `Q` via 2-pass DGKS + one-hot scatter:
        cnt_clamped = self.stem_count[:b].clamp_min(1).to(dtype=torch.float32)
        stem_mean_raw = self.stem_sum[:b] / cnt_clamped[:, None]
        stem_finite = torch.isfinite(stem_mean_raw).all(dim=-1)
        v0 = torch.where(stem_finite[:, None], stem_mean_raw, torch.zeros_like(stem_mean_raw))

        # Pass 1 & Pass 2 of DGKS / CGS2 against `q_active`:
        c1 = torch.einsum("bkd,bd->bk", q_active, v0)
        v1 = v0 - torch.einsum("bk,bkd->bd", c1, q_active)
        c2 = torch.einsum("bkd,bd->bk", q_active, v1)
        v2 = v1 - torch.einsum("bk,bkd->bd", c2, q_active)

        res_norm = torch.linalg.vector_norm(v2, dim=-1)
        can_install = (
            wait_b
            & stem_finite
            & (self.stem_count[:b] > 0)
            & torch.isfinite(res_norm)
            & (res_norm > self.rank_tol)
            & (self.rank[:b] < self.k_max)
        )
        v_unit = torch.where(
            can_install[:, None],
            v2 / res_norm.clamp_min(1e-12)[:, None],
            torch.zeros_like(v2),
        )
        slot_oh = F.one_hot(self.rank[:b].clamp(0, self.k_max - 1), self.k_max).to(dtype=torch.bool)
        write_slot = slot_oh & can_install[:, None]  # [b, K_max]

        self.q_reg[:b] = torch.where(write_slot[:, :, None], v_unit[:, None, :], self.q_reg[:b])
        self.valid_mask[:b] = self.valid_mask[:b] | write_slot
        self.rank[:b] = self.rank[:b] + can_install.to(torch.long)

        # 4. Segment & attempt transitions (`do_rep`, `do_wait`, `do_fin`):
        new_seg = rep_b | wait_b | fin_b
        self.attempt_idx[:b] = self.attempt_idx[:b] + wait_b.to(torch.long)
        self.finished[:b] = self.finished[:b] | fin_b
        self.stem_sum[:b] = torch.where(new_seg[:, None], torch.zeros_like(self.stem_sum[:b]), self.stem_sum[:b])
        self.stem_count[:b] = torch.where(new_seg, torch.zeros_like(self.stem_count[:b]), self.stem_count[:b])
        self.seg_host_tokens[:b] = torch.where(
            new_seg, torch.zeros_like(self.seg_host_tokens[:b]), self.seg_host_tokens[:b]
        )
        return h_out
