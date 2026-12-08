# Qwen3.5 Organism Field Map (`3:1` `Gated-DeltaNet` + `GQA` · Living Architectural & Mechanistic Atlas)

This document is the living mechanistic and systems map of **`Qwen3.5`** (`Qwen/Qwen3.5-{0.8B, 2B, 4B, 9B}` Base and Post checkpoints: `3:1` hybrid blocks interleaving `Gated-DeltaNet` recurrent fast-weights with partial-RoPE `GQA` full-context attention and sigmoid output gates; `248,320` BPE vocabulary with `<think>` `248068`, `</think>` `248069`, `\n\n` `271`, and `<|im_end|>` `248077`).

- **Purpose & Refinement Contract:** Read this map alongside [portia-compiler](../crates/compiler/portia-compiler/AGENTS.md), [portia-numerics](../crates/compiler/portia-numerics/AGENTS.md), and the sibling [Inkling organism field map](INKLING_FIELD_MAP.md) before designing probes, harnesses, or weight cartridges. Keep this document **state-oriented and chronology-free**: promote verified mechanisms into Sections 1–3 as `do()` counterfactuals confirm them, record measurement and harness pitfalls in Section 3, and refine open frontiers in Section 4 in place.

---

## 1. High-Level Architectural Mental Model (`10,000`-Foot View)

1. **Bipolar Recurrent Fast-Weights (`75%`) vs. Signless Full-KV Periscopes (`25%`):**
   - `0.8B` (`d = 1024`) and `2B` (`d = 2048`) run `24` blocks (`18` `Gated-DeltaNet` + `6` `GQA` at `L3, L7, L11, L15, L19, L23`); `4B` (`d = 2560`) runs `32` blocks (`24` `DeltaNet` + `8` `GQA` at `L3..L31`).
   - **`Gated-DeltaNet` has hardware subtraction:** Each step updates $S_t \in \mathbb{R}^{d_v \times d_k}$ after a `4`-tap causal depthwise `conv1d` (`d_conv = 4` on `Q, K, V`) via the non-Abelian Householder delta rule
     $$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^\top,$$
     actively subtracting stale projections along $k_t$. Roughly `51%–54%` of value heads (`146/288` on `0.8B`, `415/768` on `4B`) are **slow `Carry` heads** ($\alpha_0 > 0.95$, held high by negative `dt_bias ≈ -4.2`), while `~36%` are **fast `Scratch` heads** (`1–6` token horizon).
   - **`GQA` has distance-invariant `NoPE` keys and strictly non-negative weights:** Only `64/256` head channels rotate (`RoPE[0..64)`); **`192/256` channels are un-rotated (`NoPE[64..256)`)** with a per-head multiplicative sigmoid output gate $o_h = \sigma(w_{g,h}^\top x)\,\mathrm{Attn}_h(x) \in (0, 1)$. Because $\mathrm{softmax}(QK^\top / \sqrt{d}) \ge 0$, writing `"there is no seat_count column"` inside `<think>` still populates positive `V["seat_count"]` in `GQA` KV ("verbal self-pink-elephanting").

2. **The Endogenous `248069 -> 271` (`</think>\n\n`) `30×–96×` `DeltaNet` Commit-Hammer:**
   - Single-turn math/code RLVR post-training left passive time-constants (`A_log`, `dt_bias`) frozen ($\Delta\alpha_0 \approx 0$) while amplifying `in_proj_b` ($\beta_t$ write-gain) **`+26%` harder on slow `Carry` heads** (`+0.39%` norm growth) than fast `Scratch` heads (`-0.57%` shrinkage).
   - Across an active `<think>` block, slow `Carry` heads naturally quiet down to $\beta_t = 0.007..0.037$ ($\alpha_t = 0.999..1.000$) over the final `16` conclusion tokens, **then fire a `30×–96×` write pulse ($\beta_t = 0.52..0.87$, $\alpha_t = 0.60..0.67$) on the two exit tokens `</think>` (`248069`) and `\n\n` (`271`)** (coupled across `3` boundary tokens by `DeltaNet`'s `4`-tap `conv1d`).
   - In multi-turn tool sessions, if `<think>` rehearses a long schema or drifts into doubt, that closing hammer overwrites prior episode state (`SHOW TABLES`). Clamping **only slow `Carry` heads** ($\alpha_0 > 0.95$: $\Delta a \le -6, \Delta b \le -4$) continuously across `<think>` **through `248069` and `271`** preserves multi-turn memory (`+4.25` logit recovery on `4B` DDL-washout forks), whereas clamping fast `Scratch` heads degrades reasoning (`-7.25` logits).

3. **Two-Tier `GQA` Copy Heads (`Noun Parrots` $\perp$ `Ancestor-Action Parrots`) vs. Semantic Filter Heads:**
   - Masking `<think>` out of *all* `GQA` heads after `</think>` hurts multi-step synthesis because semantic `GQA` heads read valid filter derivations (`CASE WHEN revoked_at IS NOT NULL`) directly from `<think>`.
   - Literal copy interference concentrates in two small, surgically separable head sets left unlocked by post-training (`-0.3%..-0.6%` diffuse gate change, `sv1/sv2 = 1.05`):
     * **Noun-parrot heads (`2B` `L11.H05, L11.H01, L15.H07, L23.H00`):** Copy negated `<think>` nouns (`L11.H05 = 0.56` onto `"no seat_count"`) and prior rejected tool payloads into current structured arguments.
     * **Ancestor-dispatch parrot heads (`2B` `L19.H02`, `L19.H03`; `4B` `L23.H05`, `L27.H04`):** Attend `34%–35%` to the preceding turn/branch action label (`-5.1` to `-11.1` logits), overriding `+5.7`-logit MLP pushes toward clarification or re-verification.

4. **Native-Grain Turn Phases Over Custom Wire State Machines:**
   - Rather than imposing invented state-machine grammars onto `W_0`, phase cartridges align directly with the `5` native post-training turn states shared across reasoning/tool models: **`Think`** (`<think>..</think>\n\n`) $\to$ **`Dispatch`** (tool-vs-text hinge) $\to$ **`ToolCall`** (structured JSON/query arguments) | **`Text`** (user response) $\to$ **`ToolObs` / `ToolObsError`**.

---

## 2. Silicon Topology, Post-Training Beams, & Measured Coordinates

### 2.1 Universal `d = 0` `RMSNorm` Ballast Thermostat & Signed Phase Clocks

- **Coordinate `d = 0` = Endogenous Inverse-Temperature Ballast (`0.8B` & `4B`):**
  - `#1` global minimum of effective final LayerNorm gain `1 + w_final_ln[0]` (`0.2227` on `0.8B`, `0.709` on `4B`), `#1` vocabulary DC carrier (`|μ_emb[0]| / rms_emb[0] = 0.84–0.89`), and `#1` `down_proj` row norm (`‖W_down_L30[0, :]‖_2 = 3.48` on `4B`, `3.0×` runner-up).
  - On `4B-Base`, `1 + post_attention_layernorm[L0..L3, 0] == 0.0000` (`w = -1.0000` exact zero gate blocking early MLPs from reading `d = 0`), while final layer `N - 1` pumps `d = 0` (`u1_L23[d0] = +0.712` on `0.8B`) to scale $\|h\|_2$ in the `RMSNorm` denominator ($\beta_{\text{eff}} / \sqrt{1 + \delta_0^2 / \|h\|^2}$).
- **Signed Sub-Turn & Cross-Turn Phase Clocks (Erased by Unsigned RMS):**
  - **`0.8B`:** `(d713, d687)` (`d713`, `#1` max `1 + final_ln = 6.31`: `'</think>' -0.36, 'Plan' -0.31` vs `' Read' +0.37`).
  - **`2B`:** `L23.d_1035` flips sign twice per turn (`+1.8..+6.4` in `<think>` $\to$ `-7.4..-7.5` at dispatch $\to$ `+1.8..+2.1` inside payload); `L23.d_1816` zero-crosses across `248069 -> 271`; `L23.d_1007` tracks discovery across turns (`T0 +1.16` unprobed $\to$ `T1 -0.53` $\to$ `T4 -2.08`); `L23.d_1201` spikes (`+1.00`) on corporate proper nouns.
  - **`4B`:** `(d0, d24, d99, d192, d360, d1404)` (`d24`, `#1` `PC1(Δin_proj_b) = -0.204`, zero-crosses `-11.3..-16.0` in `<think>` $\to$ `+5.3` post-`271`; `L23.H14` `#1` Frobenius gate shift `1.57× MP` keys directly to `'\n\n'` `271`).
- **Mandatory $Q_{\text{forb}}$ Protection Rule:** Because `1 + w_final_ln[0]` is minimal, unconstrained `ker(W_U_top · diag(1 + w_final_ln))` solvers treat `d = 0` and mouth-silent clock axes as low-penalty dark sinks. Always enroll `{e_0}` and active signed clock coordinates (plus upstream `L15..L22` precursors) into $Q_{\text{forb}}$ alongside `SO(d)` radial norm preservation (`‖h'‖ = ‖h‖`).

### 2.2 Homologous 3-Stage `MLP down_proj` Post-Training Beams & `[492..1023]` Token Desert

1. **Three Homologous `W_Post - W_Base` Singular Beams (`0.8B` $\bowtie$ `4B`):**
   - **Stage 1 (`~0.75N` Coaxial Markdown `* **` Beam — `4B L22–24` `cos = 0.862 @ d1641`, `0.8B L18–20` `cos = 0.625 @ d225`):** Promotes `' *'` / `' **'` bullet lists while **directly opposing XML close prefixes** (`'"</'`, `'---</'`).
   - **Stage 2 (`N - 2` Rank-1 Multilingual `"Wait"` Capacitor — `4B L30` `1.79× MP`, `0.8B/2B L22` `1.51× MP`):** `u1(ΔW_down)` decodes directly to `' wait'`, `'Wait'` (`13784`), `' Wait'` (`13428`), and `'等待'` (`100650`).
   - **Stage 3 (`N - 1` Inline-LaTeX `'$'` + `d = 0` Thermostat — `4B L31` `2.28× MP`, `0.8B L23` `1.74× MP`):** Coupled with `u1[d0] = +0.712`.
   - **Corporate-Noun Caution Vector (`L15..L23`):** Pure `1`-noun forks (`"Limebank"` / `"Goldcombe"` / `"Limeford"` vs neutral fixtures) lift clarification/refusal by `+0.56..+0.69` logits on `2B-Post` (`+0.06..+0.25` on `-Base`, `sv1(ΔW_down_L23)` `8.6×` random).
2. **Three-Regime `<think>` Distribution (`0%` Density in `[492..1023]` Tokens):**
   - Healthy tactical reasoning finishes in **`29..491` BPE tokens** (`median = 107`, `0.04` `"Wait"`/turn). Turns exceeding `~491` tokens are trapped in absorbing limit cycles (`8.0` `"Wait"`s/turn format spin when wire syntax is underspecified, or `7.75×` line-stutter on narrow-shelf counter-fiber collapse) that run straight into budget ceilings.
   - When damping limit cycles statically, avoid linear rank-1 shrinkage `W_down - γ u1 v1^T` (which scales the `1st` productive math/code self-check equally with the `8th` spin); use a **two-lock Zener-clamped `SwiGLU` diode** (`neg_up = 0`, `SiLU(z - τ_on) - SiLU(z - τ_sat)` capping quadratic `SwiGLU` OOD tails at $O(1)$ $\Delta_{\max}$).

### 2.3 Mid-Depth (`Regime I`) Dark Counter-Fiber Seeding (`SO(V_dark)` *Plato's Key* & `Heterodyne2Port`)

- Narrower shelves (`0.8B` `d = 1024`, `2B` `d = 2048`) drop secondary relational counter-fibers (`row-per-membership -> COUNT(*)`) when taxed by schema/turn bookkeeping.
- **Why `1`-visit injection at `L_mid` (`L12..L15` on `24`-layer `2B`) synthesizes multi-clause payloads:** Injecting a norm-preserving dark seed at `L15_2B` (`L15_2B <- L20_4B` shared-prefix Procrustes `ρ = 0.9098`, BF16 mouth leak `<= 4.14e-3`, [diagonal_scanner.py](../scripts/mech_interp/diagonal_scanner.py)) feeds **`9` downstream nonlinear `GQA + SwiGLU` layers** of `2B`'s own backbone (`Regime I`), which compose full `COUNT(*) + SUM(CASE WHEN ...)` syntax when paired with the `4`-head `NoPE` noun-parrot cloak (`+2.44` margin vs `+1.69` under blanket `<think>` folding).

---

## 3. Measurement, Wire, & Harness Invariants (`Pitfalls to Avoid`)

1. **Validate Mid-Layer Edits With Full Live Suffix Forwards (`L_edit..L_final`), Never Fixed-Top Replay:** Because `8–12` downstream `DeltaNet`/`GQA`/`SwiGLU` layers nonlinearly amplify (or scrub) mid-depth dark perturbations `5×–10×` relative to `1`-step linear DLA, check both Fit gain and worst-row BF16 Guard (`<= 0.35 * sqrt(max(1, d / 1024))`) under live suffix execution.
2. **Avoid SQL-Comment Formatting (`-- ...`) for Model-Facing Diagnostics:** Code/SQL pretraining ignores `-- ...` lines (`-- sqlstate 01003` receives `0.2%–0.6%` attention mass and `0.000` signed DLA across `Base` and `Post`). Surface diagnostics as non-comment `WARNING (...)` headers ([portia-sql](../crates/cartridges/portia-sql/AGENTS.md)).
3. **Use TitleCase Proper-Noun Entities in Anodyne Benchmarks & Literal Newlines in Wire Headers:** `snake_case` entity placeholders (`fixture_tenant_mxhk`) collide with `W_0`'s SQL table-identifier prior (`DESCRIBE fixture_tenant_mxhk;`), and describing newline-separated turn blocks with comma-separated English prose triggers `100%` Turn-0 format-doubt loops before `1` example turn enters KV.
4. **Check Unigram `W_U` Norm & DC Asymmetry Before Spending SwiGLU Rank:** Formatting tokens `'\n'` (`198`, `p100`), `'\n\n'` (`271`, `p97–99.7`, `DC = -1.66`), and `':'` (`25`, `p96–98`) carry extreme `‖W_U‖_2`, while `' Probe'` (`74636`, `DC = +1.01`) and `' PRO'` (`5140`, `DC = -0.08`) sit at `cos = 0.18`.
5. **Inspect Un-Stripped `<think>` Traces & Signed Coordinates:** Summary logs omitting `<think>` conflate `DeltaNet` washout with `NoPE` self-pink-elephanting, and unsigned RMS norms mask bipolar delimiter zero-crossings (`d_1035`, `d_24`).

---

## 4. Cross-Architecture Role & Next Frontiers (`Refine in Place`)

- **`[Frontier-1]` Shared `TwoLockZenerPrism` & `Q_forb` Auditor in `portia-numerics`:** Unify two-cap orthogonal triggering (`Lock_1_Phase ⊥ Lock_2_Deficit`), `SiLU(z - τ_on) - SiLU(z - τ_sat)` Zener output saturation, `{e_0, clock}` $Q_{\text{forb}}$ protection, and `< 0.2s` CPU `RMSNorm`-ellipsoid / vocab-hull Guard checks across `Inkling2Loop` and `Qwen3.5`.
- **`[Frontier-2]` Native `<think> + <tool_call>` JSON Phase Cartridges (`0` Custom Wire State Machine):** Port the `3` domain-agnostic organs (`248069..271` slow-`Carry` MMU, `Dispatch`/`ToolCall` parrot cloaks, and `L12..15` dark counter-hypothesis seeding / `so(d)` scouting Judo) directly onto stock `Qwen3.5` native `<tool_call>` JSON tool-use as a fast `4 GB` cross-architecture universality witness alongside `Inkling-2-Mini` `TmlNativeTools`.
- **`[Frontier-3]` Virtual `2`-Pass Mid-Layer Dark Loop (`L12..L19` Transplant From `Inkling2Loop`):** Test whether repeating `Qwen3.5` layers `L12..L19` once in `ker(W_U_top)` transfers `Inkling`-style vertical dark synthesis to non-looped backbones on `Regime II` multi-hop tasks.
