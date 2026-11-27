"""
`wsp_lab.attribution_patching` — Google DeepMind Attribution Patching (`AtP*`), Exact 2-Hop
Upstream Receptor Attribution (`L16.c0998` & `L19.H04`), and Causal Path Patching Engine.
==================================================================================================

Implements three standard Google DeepMind / Neel Nanda mechanistic interpretability methods
on top of `LatentScorer` (`wsp_lab.latent_scope`):

  1. **Exact 2-Hop Upstream Receptor Attribution (`attribute_upstream_to_neuron_receptor`):**
     Given any target SwiGLU neuron `(target_layer, target_col)` (e.g., `L16.c0998` in
     `Qwen/Qwen3.5-0.8B` or `L27.c0022` in `Qwen/Qwen3-0.6B`), extracts its exact input
     receptor vectors in `1024-D` residual space:
       `u_gate = (gamma_mlp_norm^(L) * W_gate^(L)[c, :]) / RMS(h_{L,in}(t*))`
       `u_up   = (gamma_mlp_norm^(L) * W_up^(L)[c, :])   / RMS(h_{L,in}(t*))`
     and computes the linearized local sensitivity of the SwiGLU activation
     `a_{L,c} = SiLU(g) * u` at `t*`:
       `u_receptor = (da_{L,c}/dg) * u_gate + (da_{L,c}/du) * u_up`
     (oriented with `sign(a_{L,c})` so positive receptor score pushes `L16.c0998` toward
     firing `' wait'`). Decomposes `h_{L,in}(t*)` linearly across all upstream sublayers
     `L00..L_{L-1}` and all individual upstream SwiGLU MLP columns `L00.cxxxx .. L15.cxxxx`.

  2. **Gradient-Based Attribution Patching (`compute_atp_star`, Nanda 2023 / Kramár et al. 2024):**
     Given a matched pair `(flow_text, flinch_text)` (and step-boundary positions
     `(t_flow, t_flinch)`), runs forward + backward (`torch.autograd`) on the contrast metric
     `M = logit('Wait') - logit('</think>')` evaluated with the 2-step integrated/midpoint
     gradient `(grad(flow) + grad(flinch)) / 2` to avoid saturation nonlinearity:
       `AtP*_sublayer(l) = <Δh_flinch^(l) - Δh_flow^(l), (grad_h(flow) + grad_h(flinch)) / 2>`
       `AtP*_neuron(l,c) = (a_flinch(l,c) - a_flow(l,c)) * (grad_a(flow) + grad_a(flinch)) / 2`
     Surfaces upstream `L08..L15` sublayers and SwiGLU neurons whose *indirect* multi-hop
     causal effect on `'Wait'` is strong even when their 1-hop direct `DLA` to `W_U` is near zero.

  3. **Exact Causal Activation & Path Patching (`run_causal_path_patching`):**
     Verifies `AtP*` and receptor discoveries with true forward interventions on held-out
     competition `MATH` problems:
       - Exact `Source Layer (L08..L15) × Receiver Node (L16.c0998, L18.c1261, L19.H04,
         L20.c1111, Direct W_U)` causal path-patching matrix (in logits),
       - Direct vs. `L16.c0998`-mediated vs. `L18.c1261`/`L20.c1111`-mediated path decomposition
         when patching `L11..L15` from `flow -> flinch`,
       - Synergistic circuit intervention comparing:
           (i)   Baseline unedited flinch state,
           (ii)  Zeroing `L16.c0998` alone (`#1` Arsonist),
           (iii) Zeroing Top-10 1-Hop `DLA` neurons,
           (iv)  Damping/Zeroing Top-10 `AtP*` upstream + downstream neurons, and
           (v)   Combining Top-10 `AtP*` neuron damping with a `1.5x` gain boost on the
                 `L19.H04` Anti-Repetition Firefighter head.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import latent_scope as _latent_scope_mod
from ..latent_scope import LatentScorer
from ...model_hooks import _get_norm_eps, _get_norm_multiplier

from .records import (
    AtPStarReport,
    NeuronAtPStarRecord,
    ReceptorAttributionReport,
    SublayerAtPStarRow,
    UpstreamNeuronReceptorRecord,
    UpstreamSublayerReceptorRow,
    _CJK_CHAR_GLOSS,
    _CJK_GLOSS_MAP,
    _clean_plot_token,
)
from .receptor import (
    _decode_col_raw_and_plot_tokens,
    attribute_upstream_to_neuron_receptor,
    compute_softcapped_swiglu_2hop_receptor,
)
from .atp import _run_single_pass_with_backprop_hooks, compute_atp_star
from .causal_paths import run_causal_path_patching
from .figures import render_atp_circuit_figures
