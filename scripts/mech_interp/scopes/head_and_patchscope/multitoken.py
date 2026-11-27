from __future__ import annotations

from .. import head_and_patchscope as _pkg
from . import Any, Dict, List, Optional, PatchscopeCellResult, Sequence, Tuple, np, torch


class _MultiTokenPatchscopes:
    @torch.no_grad()
    def extract_source_hidden_states(
        self,
        source_text: str,
    ) -> Tuple[torch.Tensor, Sequence[torch.Tensor]]:
        """Run a single forward pass on `source_text` and return `(input_ids, hidden_states[1:])`."""
        enc = self.tokenizer(
            source_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        out = self.model(
            input_ids=enc.input_ids, output_hidden_states=True, use_cache=False
        )
        return enc.input_ids, out.hidden_states[1:]

    @torch.no_grad()
    def run_multitoken_patchscope(
        self,
        source_text: str,
        source_pos: int,
        source_layer: int,
        target_prompt: str,
        target_layer: Optional[int] = None,
        max_new_tokens: int = 8,
        source_hidden_states: Optional[Sequence[torch.Tensor]] = None,
        step_label: str = "",
        target_prompt_name: str = "inspection",
        clean_token_fn: Optional[Any] = None,
    ) -> PatchscopeCellResult:
        """
        Open-Ended Multi-Token Patchscope (`Ghandeharioun et al. 2024`, Google Research / DeepMind):
          1. Extracts `h_src = h_{source_layer}(source_pos)` from the math rollout.
          2. Tokenizes the clean inspection prompt `target_prompt` of length `T_tgt` and locks
             the patch position `t_patch = T_tgt - 1` (the final token of the inspection prompt).
          3. Hooks `layers[target_layer]` (default `target_layer = source_layer`) at token index
             `t_patch = T_tgt - 1` to replace `h_tgt(t_patch)` with RMS-norm-matched `h_src`:
               `h_patched = h_src * (||h_tgt(t_patch)||_2 / (||h_src||_2 + 1e-8))`
          4. Greedily generates `max_new_tokens` tokens while keeping `t_patch = T_tgt - 1`
             clamped to `h_patched`, decoding mid-layer `L06..L23` states into readable
             multi-token phrases!
        """
        l_src = max(0, min(int(source_layer), self.n_layers - 1))
        l_tgt = (
            max(0, min(int(target_layer), self.n_layers - 1))
            if target_layer is not None
            else l_src
        )

        if source_hidden_states is None:
            _, source_hidden_states = self.extract_source_hidden_states(source_text)

        h_layer_src = source_hidden_states[l_src][0].float()
        t_src = max(0, min(int(source_pos), int(h_layer_src.shape[0]) - 1))
        h_src = h_layer_src[t_src]
        src_norm = float(torch.linalg.norm(h_src).item())

        tgt_enc = self.tokenizer(
            target_prompt, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        cur_ids = tgt_enc.input_ids
        t_patch = int(cur_ids.shape[1]) - 1

        orig_norm_box: List[float] = []

        def _patch_hook(mod, args, out):
            h_out = out[0] if isinstance(out, tuple) else out
            h_clone = h_out.clone()
            orig_vec = h_clone[0, t_patch].float()
            orig_n = torch.linalg.norm(orig_vec)
            if not orig_norm_box:
                orig_norm_box.append(float(orig_n.item()))
            patched_vec = h_src * (orig_n / (src_norm + 1e-8))
            h_clone[0, t_patch] = patched_vec.to(h_clone.dtype)
            if isinstance(out, tuple):
                return (h_clone,) + out[1:]
            return h_clone

        gen_ids: List[int] = []
        gen_toks: List[str] = []
        first_top1_prob = 0.0
        step0_wait_minus_close = 0.0

        handle = self.layers[l_tgt].register_forward_hook(_patch_hook)
        try:
            for step_i in range(max_new_tokens):
                out_step = self.model(input_ids=cur_ids, use_cache=False)
                logits_last = out_step.logits[0, -1].float()
                probs_last = _pkg.F.softmax(logits_last, dim=-1)

                if step_i == 0:
                    step0_wait_minus_close = float(
                        (
                            logits_last[self.wait_tok_id]
                            - logits_last[self.think_end_tok_id]
                        ).item()
                    )
                    first_top1_prob = float(torch.max(probs_last).item())

                next_id = int(torch.argmax(logits_last).item())
                gen_ids.append(next_id)
                gen_toks.append(self.tokenizer.decode([next_id]))
                next_tensor = torch.tensor(
                    [[next_id]], dtype=cur_ids.dtype, device=self.device
                )
                cur_ids = torch.cat([cur_ids, next_tensor], dim=1)
        finally:
            handle.remove()

        raw_phrase = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        one_line_phrase = raw_phrase.replace("\n", "\\n").strip()
        if clean_token_fn is not None:
            clean_phrase = clean_token_fn(one_line_phrase)
        else:
            clean_phrase = one_line_phrase

        return _pkg.PatchscopeCellResult(
            source_layer=l_src,
            target_layer=l_tgt,
            source_pos=t_src,
            step_label=step_label or f"t={t_src}",
            target_prompt_name=target_prompt_name,
            target_prompt=target_prompt,
            source_norm=src_norm,
            target_orig_norm=orig_norm_box[0] if orig_norm_box else src_norm,
            generated_token_ids=gen_ids,
            generated_tokens=gen_toks,
            decoded_phrase=one_line_phrase,
            clean_plot_phrase=clean_phrase,
            first_token_top1_prob=first_top1_prob,
            wait_minus_close_logit_step0=step0_wait_minus_close,
        )

    @torch.no_grad()
    def run_multitoken_patchscope_grid(
        self,
        source_text: str,
        positions: Sequence[int],
        position_labels: Sequence[str],
        layers: Sequence[int] = (6, 9, 11, 13, 15, 16, 18, 20, 23),
        target_prompt: str = "Summary of the mathematical result reached so far: ",
        target_prompt_name: str = "summary_inspection",
        target_layer_mode: str = "same",  # "same" (l_tgt = l_src) or int target layer
        max_new_tokens: int = 7,
        clean_token_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate Open-Ended Multi-Token Patchscopes across a 2D `Layer × Position/Step` grid,
        returning structured phrases, probabilities, and step-0 `logit('Wait') - logit('</think>')`
        margins ready for `seaborn.heatmap(..., annot=phrase_grid, fmt="")`.
        """
        _, src_hs = self.extract_source_hidden_states(source_text)
        valid_layers = [l for l in layers if 0 <= int(l) < self.n_layers]
        n_l = len(valid_layers)
        n_p = len(positions)

        phrase_grid: List[List[str]] = [["" for _ in range(n_p)] for _ in range(n_l)]
        clean_grid: List[List[str]] = [["" for _ in range(n_p)] for _ in range(n_l)]
        margin_grid = np.zeros((n_l, n_p), dtype=np.float64)
        prob_grid = np.zeros((n_l, n_p), dtype=np.float64)
        cells: List[PatchscopeCellResult] = []

        for r_i, l_src in enumerate(valid_layers):
            l_tgt = l_src if target_layer_mode == "same" else int(target_layer_mode)
            for c_i, (pos, lbl) in enumerate(zip(positions, position_labels)):
                cell = self.run_multitoken_patchscope(
                    source_text=source_text,
                    source_pos=pos,
                    source_layer=l_src,
                    target_prompt=target_prompt,
                    target_layer=l_tgt,
                    max_new_tokens=max_new_tokens,
                    source_hidden_states=src_hs,
                    step_label=lbl,
                    target_prompt_name=target_prompt_name,
                    clean_token_fn=clean_token_fn,
                )
                cells.append(cell)
                phrase_grid[r_i][c_i] = cell.decoded_phrase
                clean_grid[r_i][c_i] = cell.clean_plot_phrase
                margin_grid[r_i, c_i] = cell.wait_minus_close_logit_step0
                prob_grid[r_i, c_i] = cell.first_token_top1_prob

        return {
            "layers": valid_layers,
            "positions": list(positions),
            "position_labels": list(position_labels),
            "target_prompt_name": target_prompt_name,
            "target_prompt": target_prompt,
            "phrase_grid": phrase_grid,
            "clean_plot_grid": clean_grid,
            "wait_minus_close_grid": margin_grid,
            "first_token_prob_grid": prob_grid,
            "cells": cells,
        }
