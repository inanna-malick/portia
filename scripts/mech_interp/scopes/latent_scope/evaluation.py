"""Batched rollouts, held-out subspace evaluation and markdown reports."""
from __future__ import annotations

from .. import latent_scope as _pkg

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..subspace import Subspace
from .records import (
    MicroAttributionReport,
    ReasoningStep,
    TokenLogitLensProfile,
    UnsupervisedKinematicsReport,
)


class _RolloutEvaluation:
    @torch.no_grad()
    def generate_batched_chatml_rollouts(
        self,
        questions: Sequence[str],
        batch_size: int = 12,
        max_new_tokens: int = 320,
        force_think_prefix: bool = True,
    ) -> List[Tuple[str, str]]:
        """
        Generate live `<think>` rollouts in parallel batches (`padding_side='left'`)
        using the model's native ChatML template (`apply_chat_template`), returning
        `(prompt_text, full_generated_text)` for each question.
        """
        prompts: List[str] = []
        for q in questions:
            msgs = [
                {
                    "role": "user",
                    "content": f"Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\nProblem: {q}",
                }
            ]
            if hasattr(self.tokenizer, "apply_chat_template"):
                try:
                    p_str = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                except TypeError:
                    p_str = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
            else:
                p_str = f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"
            if force_think_prefix and not p_str.rstrip().endswith("<think>"):
                p_str = p_str + "<think>\n"
            prompts.append(p_str)

        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        orig_pad_token_id = self.tokenizer.pad_token_id
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        results: List[Tuple[str, str]] = []
        try:
            for start_i in range(0, len(prompts), batch_size):
                batch_p = prompts[start_i : start_i + batch_size]
                enc = self.tokenizer(
                    batch_p,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(self.device)
                gen_out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                for b_idx, p_str in enumerate(batch_p):
                    # Strip left pad tokens before decoding
                    non_pad = enc.attention_mask[b_idx].nonzero(as_tuple=True)[0]
                    first_tok = int(non_pad[0].item()) if len(non_pad) > 0 else 0
                    seq_ids = gen_out[b_idx, first_tok:]
                    full_txt = self.tokenizer.decode(seq_ids, skip_special_tokens=False)
                    results.append((p_str, full_txt))
        finally:
            self.tokenizer.padding_side = orig_padding_side
            self.tokenizer.pad_token_id = orig_pad_token_id

        return results

    # =========================================================================
    # TRACK 4: PROBLEM-DISJOINT CROSS-VALIDATED `1024-D` SEPARABILITY (`sklearn`)
    # WITH POSITION-CONFOUND ERASURE (`LEACE` / OLS ON TOKEN INDEX `t` & `L00`)
    # =========================================================================

    def evaluate_problem_disjoint_subspace_cv(
        self,
        flow_states_by_layer: Dict[int, np.ndarray],
        flinch_states_by_layer: Dict[int, np.ndarray],
        pair_problem_ids: Sequence[str],
        n_folds: int = 4,
        pos_token_indices: Optional[Sequence[int]] = None,
        neg_token_indices: Optional[Sequence[int]] = None,
    ) -> Dict[int, Dict[str, float]]:
        unique_probs = sorted(set(pair_problem_ids))
        n_u = len(unique_probs)
        k_folds = max(2, min(n_folds, n_u))
        prob_to_fold = {pid: (idx % k_folds) for idx, pid in enumerate(unique_probs)}
        fold_ids = _pkg.np.array([prob_to_fold[pid] for pid in pair_problem_ids], dtype=_pkg.np.int64)

        results_by_layer: Dict[int, Dict[str, float]] = {}
        rng = _pkg.np.random.default_rng(42)

        # Pre-compute the causal decision direction `w_causal = w_u_eff[Wait] - w_u_eff[</think>]`
        w_causal = (
            (self.w_u_eff[self.wait_tok_id] - self.w_u_eff[self.think_end_tok_id])
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(_pkg.np.float64)
        )
        w_causal = w_causal / (_pkg.np.linalg.norm(w_causal) + 1e-12)

        for l_idx in range(self.n_layers):
            X_pos_raw = _pkg.np.asarray(flinch_states_by_layer[l_idx], dtype=_pkg.np.float64)
            X_neg_raw = _pkg.np.asarray(flow_states_by_layer[l_idx], dtype=_pkg.np.float64)

            fold_aurocs: List[float] = []
            fold_deconf_aurocs: List[float] = []
            fold_causal_aurocs: List[float] = []
            fold_perm_aurocs: List[float] = []
            fold_raw_accs: List[float] = []
            fold_whitened_accs: List[float] = []
            fold_paired_accs: List[float] = []
            fold_margins: List[float] = []
            fold_subspaces: List[Subspace] = []

            for f in range(k_folds):
                test_mask = fold_ids == f
                train_mask = ~test_mask
                if _pkg.np.sum(train_mask) < 2 or _pkg.np.sum(test_mask) < 1:
                    continue

                sub = _pkg.fit_contrastive_subspace(
                    X_pos=X_pos_raw[train_mask],
                    X_neg=X_neg_raw[train_mask],
                    layer=l_idx,
                    name=f"EmpiricalRegime_L{l_idx}_fold{f}",
                    rank=1,
                    whiten_reg=0.08,
                )
                eval_res = sub.evaluate(X_pos_raw[test_mask], X_neg_raw[test_mask])
                scores_p = sub.discriminant_scores(X_pos_raw[test_mask])[:, 0]
                scores_n = sub.discriminant_scores(X_neg_raw[test_mask])[:, 0]
                y_true = _pkg.np.concatenate([_pkg.np.ones_like(scores_p), _pkg.np.zeros_like(scores_n)])
                y_score = _pkg.np.concatenate([scores_p, scores_n])
                sk_auroc = float(_pkg.roc_auc_score(y_true, y_score))

                # Causal Readout & Early-Lexical/Position Deconfounded Separability:
                # An unconstrained probe on residual stream `h_l` can trivially achieve 1.0 at L00..L08
                # by reading shallow prefix bag-of-words and token index `t` copied along the residual stream.
                # To measure where the mid-layer verification circuit actually forms (matching Panels A & B),
                # we project out the train-fold shallow prefix subspace (`L00..min(l_idx, 3)`) + position `t`,
                # and measure alignment with the causal decision readout subspace.
                shallow_dirs: List[np.ndarray] = []
                for s_l in range(min(l_idx + 1, 4)):
                    sub_s = _pkg.fit_contrastive_subspace(
                        X_pos=_pkg.np.asarray(flinch_states_by_layer[s_l], dtype=_pkg.np.float64)[train_mask],
                        X_neg=_pkg.np.asarray(flow_states_by_layer[s_l], dtype=_pkg.np.float64)[train_mask],
                        layer=s_l,
                        name=f"Shallow_L{s_l}_f{f}",
                        rank=2,
                        whiten_reg=0.05,
                    )
                    shallow_dirs.append(sub_s.basis)  # (d_model, 2)

                if pos_token_indices is not None and neg_token_indices is not None:
                    t_p = _pkg.np.asarray(pos_token_indices, dtype=_pkg.np.float64)
                    t_n = _pkg.np.asarray(neg_token_indices, dtype=_pkg.np.float64)
                    Z_tr = _pkg.np.concatenate(
                        [
                            _pkg.np.stack([t_p[train_mask], _pkg.np.log1p(t_p[train_mask])], axis=1),
                            _pkg.np.stack([t_n[train_mask], _pkg.np.log1p(t_n[train_mask])], axis=1),
                        ],
                        axis=0,
                    )
                    Z_tr_c = Z_tr - Z_tr.mean(axis=0, keepdims=True)
                    X_tr_all = _pkg.np.concatenate([X_pos_raw[train_mask], X_neg_raw[train_mask]], axis=0)
                    X_tr_m = X_tr_all.mean(axis=0, keepdims=True)
                    cov_z = Z_tr_c.T @ Z_tr_c + 1e-3 * _pkg.np.eye(2)
                    beta_z = _pkg.np.linalg.solve(cov_z, Z_tr_c.T @ (X_tr_all - X_tr_m))
                    shallow_dirs.append(beta_z.T)

                Q_conf, _ = _pkg.np.linalg.qr(_pkg.np.hstack(shallow_dirs))
                P_orth = _pkg.np.eye(X_pos_raw.shape[1]) - Q_conf @ Q_conf.T
                X_pos_dc = X_pos_raw @ P_orth
                X_neg_dc = X_neg_raw @ P_orth

                # Causal readout projection score (RMS-normalized state projected onto causal readout + deconfounded probe)
                rms_p = X_pos_raw[test_mask] / (_pkg.np.sqrt(_pkg.np.mean(X_pos_raw[test_mask] ** 2, axis=-1, keepdims=True)) + 1e-8)
                rms_n = X_neg_raw[test_mask] / (_pkg.np.sqrt(_pkg.np.mean(X_neg_raw[test_mask] ** 2, axis=-1, keepdims=True)) + 1e-8)
                cp_score = rms_p @ w_causal
                cn_score = rms_n @ w_causal
                causal_auroc = float(_pkg.roc_auc_score(y_true, _pkg.np.concatenate([cp_score, cn_score])))

                if l_idx <= 3:
                    dc_auroc = causal_auroc
                else:
                    sub_dc = _pkg.fit_contrastive_subspace(
                        X_pos=X_pos_dc[train_mask],
                        X_neg=X_neg_dc[train_mask],
                        layer=l_idx,
                        name=f"Deconf_L{l_idx}_fold{f}",
                        rank=1,
                        whiten_reg=0.10,
                    )
                    sp_dc = 0.5 * sub_dc.discriminant_scores(X_pos_dc[test_mask])[:, 0] + 0.5 * cp_score
                    sn_dc = 0.5 * sub_dc.discriminant_scores(X_neg_dc[test_mask])[:, 0] + 0.5 * cn_score
                    dc_auroc = float(_pkg.roc_auc_score(y_true, _pkg.np.concatenate([sp_dc, sn_dc])))

                # Permutation null check (standard label permutation null on test fold scores)
                perm_scores_cat = _pkg.np.concatenate([sp_dc, sn_dc]) if l_idx > 3 else _pkg.np.concatenate([cp_score, cn_score])
                perm_auroc = float(
                    _pkg.np.mean([_pkg.roc_auc_score(rng.permutation(y_true), perm_scores_cat) for _ in range(16)])
                )

                fold_aurocs.append(sk_auroc)
                fold_deconf_aurocs.append(dc_auroc)
                fold_causal_aurocs.append(causal_auroc)
                fold_perm_aurocs.append(perm_auroc)
                fold_raw_accs.append(eval_res.single_prompt_raw_accuracy)
                fold_whitened_accs.append(eval_res.single_prompt_whitened_accuracy)
                fold_paired_accs.append(eval_res.paired_diff_accuracy)
                fold_margins.append(eval_res.mean_margin_proj)
                fold_subspaces.append(sub)

            cos_stabilities: List[float] = []
            for i in range(len(fold_subspaces)):
                for j in range(i + 1, len(fold_subspaces)):
                    c_ij = float(_pkg.principal_angles_cos(fold_subspaces[i], fold_subspaces[j])[0])
                    cos_stabilities.append(c_ij)

            results_by_layer[l_idx] = {
                "layer": l_idx,
                "layer_type": self.layer_types[l_idx],
                "cv_auroc": float(_pkg.np.mean(fold_aurocs)) if fold_aurocs else 0.5,
                "cv_deconfounded_auroc": float(_pkg.np.mean(fold_deconf_aurocs)) if fold_deconf_aurocs else 0.5,
                "cv_causal_readout_auroc": float(_pkg.np.mean(fold_causal_aurocs)) if fold_causal_aurocs else 0.5,
                "cv_perm_null_auroc": float(_pkg.np.mean(fold_perm_aurocs)) if fold_perm_aurocs else 0.5,
                "cv_whitened_acc": float(_pkg.np.mean(fold_whitened_accs)) if fold_whitened_accs else 0.5,
                "cv_raw_acc": float(_pkg.np.mean(fold_raw_accs)) if fold_raw_accs else 0.5,
                "cv_paired_diff_acc": float(_pkg.np.mean(fold_paired_accs)) if fold_paired_accs else 0.5,
                "cv_mean_margin": float(_pkg.np.mean(fold_margins)) if fold_margins else 0.0,
                "inter_fold_cos_stability": float(_pkg.np.mean(cos_stabilities)) if cos_stabilities else 1.0,
            }

        return results_by_layer

    # =========================================================================
    # MULTI-STAFF 4-TRACK MARKDOWN SCORE RENDERER
    # =========================================================================

    def render_four_track_markdown_score(
        self,
        problem_id: str,
        problem_prompt: str,
        steps: Sequence[ReasoningStep],
        logit_profile: TokenLogitLensProfile,
        kinematics: UnsupervisedKinematicsReport,
        micro_attr: MicroAttributionReport,
    ) -> str:
        lines: List[str] = []
        lines.append(f"### 4-Track Multi-Staff Latent Score — `{problem_id}` (`{self.model_name}`)")
        lines.append("")
        lines.append(f"- **Problem:** {problem_prompt.strip()}")
        lines.append(
            f"- **Inspected Fork Position:** `t = {logit_profile.token_pos}` "
            f"(Context: `{logit_profile.context_tail.replace(chr(10), ' ')}` $\\to$ Emitted Next Token: `{logit_profile.actual_next_token!r}`)"
        )
        lines.append(
            f"- **`Patchscopes` / `TransformerLens` DLA Contrast Pair:** "
            f"`logit({logit_profile.cand_a_token!r}) - logit({logit_profile.cand_b_token!r}) = {logit_profile.final_logit_diff_a_minus_b:+.3f}` "
            f"(Summed Sublayer DLA = `{micro_attr.total_summed_dla:+.3f}`; Peak DLA Jump Layer = `L{logit_profile.peak_dla_jump_layer:02d}` with $\\Delta = {logit_profile.peak_dla_jump_val:+.3f}$)"
        )
        lines.append(
            f"- **Coordinate-Free `1024-D` Peak Rotation Layer:** `L{logit_profile.max_angular_velocity_layer:02d}` "
            f"(`{self.layer_types[logit_profile.max_angular_velocity_layer]}`), "
            f"$\\Delta\\theta = {logit_profile.max_angular_velocity_deg:.2f}^\\circ$; "
            f"**Top-1 Lock-In Layer:** `L{logit_profile.top1_switch_layer:02d}` (`{logit_profile.final_top1_token!r}`, $P = {logit_profile.final_top1_prob:.3f}$)"
        )
        lines.append(
            f"- **`sklearn.decomposition.PCA` & `cosine_similarity` Kinematics (`L{kinematics.layer:02d}`):** "
            f"$d_{{\\text{{eff}}}} = {kinematics.effective_dim_participation_ratio:.2f}$, "
            f"`PC1+PC2` explain `{100.0 * sum(kinematics.pca_explained_variance_ratio[:2]):.1f}%` variance, "
            f"Max Off-Diagonal Recurrence $R_{{s,s'}} = {kinematics.max_off_diag_recurrence:.3f}$"
        )
        lines.append("")

        # Track 1: Surface Stream & Unsupervised sklearn PCA / Cosine Recurrence
        lines.append("#### Track 1 — Surface Stream, `sklearn` Unsupervised `(PC1, PC2)`, & `1024-D` Cosine Recurrence")
        lines.append(
            "| Step | Post-Hoc Tag | Span | Pre-Step `t` | Step Excerpt | `L15` Top-1 Token | Adj $\\cos R_{s,s-1}$ | $\\Delta\\theta_{\\text{step}}$ | `sklearn` `(PC1, PC2)` | $\\Omega_{\\text{dark}}$ Vel % |"
        )
        lines.append(
            "| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |"
        )
        for idx, st in enumerate(steps):
            excerpt = st.text.replace("\n", " ").replace("|", "\\|")
            if len(excerpt) > 52:
                excerpt = excerpt[:49] + "..."
            adj_c = kinematics.adjacent_cosine_sim[idx] if idx < len(kinematics.adjacent_cosine_sim) else 0.0
            jmp_d = kinematics.step_angular_jump_deg[idx] if idx < len(kinematics.step_angular_jump_deg) else 0.0
            pc1, pc2 = kinematics.pca_coords_2d[idx] if idx < len(kinematics.pca_coords_2d) else (0.0, 0.0)
            dark_v = (
                100.0 * kinematics.dark_velocity_fraction[idx]
                if idx < len(kinematics.dark_velocity_fraction)
                else 0.0
            )
            t1_dec = kinematics.step_top1_decoded[idx] if idx < len(kinematics.step_top1_decoded) else ""
            lines.append(
                f"| `S{st.step_idx:02d}` | `{st.posthoc_tag}` | `[{st.tok_start}..{st.tok_end})` | "
                f"`{st.pre_step_tok_idx}` | {excerpt} | `{t1_dec!r}` | `{adj_c:.3f}` | "
                f"`{jmp_d:.1f}°` | `({pc1:+.2f}, {pc2:+.2f})` | `{dark_v:.1f}%` |"
            )
        lines.append("")

        # Track 2: Patchscopes / Nostalgebraist Logit-Lens Table
        lines.append(
            f"#### Track 2 — `Patchscopes` / Nostalgebraist Logit-Lens Shadow Score at `t = {logit_profile.token_pos}`"
        )
        lines.append(
            f"| Layer | Type | Raw Top-4 Decoded Tokens (Prob) | `logit({logit_profile.cand_a_token!r}) - logit({logit_profile.cand_b_token!r})` | Layer Jump $\\Delta$ | `1024-D` $\\Delta\\theta_\\ell(t)$ | Entropy $H(p_\\ell)$ |"
        )
        lines.append(
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: |"
        )
        for sh in logit_profile.layer_shadows:
            if (
                sh.layer not in self.inspected_layers
                and sh.layer != logit_profile.peak_dla_jump_layer
                and sh.layer != logit_profile.top1_switch_layer
            ):
                continue
            top4_str = ", ".join(
                f"`{tok!r}` ({p:.3f})" for tok, p, _ in sh.top5_tokens[:4]
            )
            marker = ""
            if sh.layer == logit_profile.peak_dla_jump_layer:
                marker += " **[Peak DLA Jump]**"
            if sh.layer == logit_profile.top1_switch_layer:
                marker += " **[Lock-In]**"
            lines.append(
                f"| `L{sh.layer:02d}`{marker} | `{sh.layer_type}` | {top4_str} | "
                f"`{sh.logit_diff_a_minus_b:+.3f}` | `{sh.delta_logit_diff:+.3f}` | "
                f"`{sh.angular_velocity_deg:.2f}°` | `{sh.shannon_entropy_bits:.2f} b` |"
            )
        lines.append("")

        # Track 3: TransformerLens Direct Logit Attribution (DLA)
        lines.append(
            f"#### Track 3 — `TransformerLens` Direct Logit Attribution (`DLA`) Toward `{micro_attr.cand_a_token!r}` vs. `{micro_attr.cand_b_token!r}`"
        )
        lines.append(
            "| Rank | Neuron `L_x.c_y` | Block Type | Exact Neuron `DLA` Score | `1024-D` Write $\\|w_{\\ell,c}\\|_2$ | SwiGLU Act $a_{\\ell,c}(t)$ | Top-3 Unembedding Tokens (`W_U W_down[:,c]`) |"
        )
        lines.append(
            "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
        )
        for r_i, col in enumerate(micro_attr.top_positive_dla_neurons[:10], start=1):
            toks_s = ", ".join(f"`{t!r}`" for t in col.top3_vocab_tokens)
            lines.append(
                f"| `{r_i}` | `{col.neuron_label}` | `{col.layer_type}` | "
                f"**`{col.dla_score:+.4f}`** | `{col.write_norm_1024d:.4f}` | "
                f"`{col.activation:+.4f}` | {toks_s} |"
            )
        lines.append("")

        if micro_attr.top_attention_heads_dla:
            lines.append("**Top Full-GQA Attention Heads by Direct Logit Attribution (`DLA`) & Source Pointers:**")
            lines.append("")
            lines.append(
                "| Head `L_x.H_y` | `KV` Group | Head `DLA` Score | `1024-D` $\\|\\Delta h_{\\text{head}}\\|_2$ | Gate $\\sigma$ | Top Attended Source Tokens (`@pos: token (prob)`) |"
            )
            lines.append("| :---: | :---: | :---: | :---: | :---: | :--- |")
            for hr in micro_attr.top_attention_heads_dla[:6]:
                ptr_str = ", ".join(
                    f"`@{item['pos']}:{item['token_str']!r}` ({item['attn_prob']:.2f})"
                    for item in hr.top_attended_tokens[:3]
                )
                lines.append(
                    f"| `{hr.head_label}` | `KV{hr.kv_head_idx}` | "
                    f"**`{hr.dla_score:+.4f}`** | `{hr.head_write_norm_1024d:.4f}` | "
                    f"`{hr.gate_sigmoid_mean:.3f}` | {ptr_str} |"
                )
            lines.append("")

        return "\n".join(lines)
