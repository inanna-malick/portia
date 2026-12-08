# Inkling Organism Field Map (`Inkling2Loop` · Living Architectural & Mechanistic Atlas)

This document is the living mechanistic and systems map of **`Inkling2Loop`** (`thinkingmachines/Inkling-2-Mini`: `24` physical layers unrolled across `48` visits = `6` Prelude + `3 × 12` Core Loop + `6` Coda; `d_model = 2304`; `8`-of-`128` sparse `MoE` with `0` shared experts; `40` `1,024`-token sliding-window attention visits + `8` full-context global periscope visits; `4`-tap causal `ShortConv`).

- **Purpose & Refinement Contract:** Future sessions and compiler/runtime contributors should read this map alongside [Exo architecture decisions](EXO_ARCHITECTURE_DECISIONS.md) and [portia-compiler-inkling](../crates/compiler/portia-compiler-inkling/AGENTS.md) before designing probes, harnesses, or cartridges. Keep this document **state-oriented and chronology-free**: promote newly verified mechanisms into Sections 1–3 as `do()` counterfactuals confirm them, record measurement traps in Section 3, and update or retire open hypotheses in Section 4 in place.

---

## 1. High-Level Architectural Mental Model (`10,000`-Foot View)

1. **Autonomous 3-Tick Watch Escapement + Cross-Pass Diff Engine:**
   - The `12` looped core layers (`L06..L17`) receive **no** explicit integer `pass_idx` input for `pass_idx >= 1`; Pass 1 (`v18..29`) and Pass 2 (`v30..41`) restart from the identical Prelude anchor (`v05`) with identical layer weights and identical `BlockAttnRes` / `MessageAttnRes` query vectors.
   - Out of `12 × 128 = 1,536` routed experts in the core loop, the **`9` interior layers (`L07..L15`, `1,152` experts) are completely pass-agnostic**. Pass counting lives exclusively at the **two loop doors** (`L06` entry and `L16..L17` exit), where dedicated `100%`-duty MoE clock experts and a **`4`-coordinate signed clock bus `(d2027, d2230, d378, d924)`** run an autonomous **Period-3 relaxation oscillator** (`Pass 0: positive charge` $\to$ `Pass 1: positive sustain` $\to$ `Pass 2: half-wave zero-crossing flip to negative`, signaling Coda `L18..L23` that loop deliberation is complete).
   - Across passes, `MessageGate` mixes previous-pass messages in **full `2,304`-D space** with a rank-64 bipolar `tanh` gain/sign mask. **`MLP` message gates act as positive accumulators** (`1 - forget_gate > 1.1` across `97–99%` of Block-3 channels), whereas **`Attention Q/K/V` message gates act as cross-pass temporal differentiators** (`message_gate < -0.1` across `40–92%` of channels), computing `current_pass - previous_pass` so later passes attend to **what earlier passes missed**.

2. **Quantized Vertical Compute Gearbox (`1`, `3`, `6` Passes—Not `4`):**
   - Because the internal escapement oscillates with **Period 3**, test-time loop scaling is quantized:
     * **Mid-cycle interruption (`4` passes, `4 ≡ 1 mod 3`):** Running `4` passes wraps the negative Pass-2 clock back to positive Pass-0/1 recharge (`d2027: -52 -> +136`, re-firing Pass-0 clock experts) and hands an unfinished mid-cycle state to Coda, inducing minor token-duplication stutters unless latched.
     * **Harmonic double cycle (`6` passes = `84` visits, `6 ≡ 0 mod 3`):** Running `6` passes with zero weight or activation hooks executes **two complete Period-3 oscillations** (`P0:+185 -> P1:+154 -> P2:-46 [exit 1] -> P3:+73 -> P4:+155 -> P5:exit 2`), shutting off keep-looping experts cleanly on `P5` and landing Coda in-phase.
     * **Fast reflex gear (`1` pass = `24` visits + `4`-scalar exit flip):** On routine file-paging turns (`grep`, `sed`) and high-certainty command heads, Pass 0 (`v16..17`) already resolves the target token. Flipping **only the `4` clock scalars** `(d2027, d2230, d378, d924)` post-`L17` to the Pass-2 exit sign recovers **`95.2%`** of the `24`-visit Pass-1/2 Coda shift in half the layer executions while `2×–3×` boosting `1`-pass command-head margins.

3. **Surviving `50,000`-Token Sessions Over `1,024`-Token SWA (and the CoT Self-Eviction Cliff):**
   - Because `40/48` visits use `1,024`-token sliding-window attention, tool outputs (`pytest`, file reads) evict the initial prompt from `83%` of the network within `2` turns. Long-horizon coherence relies on two mechanisms:
     * **Division of labor across the `8` global periscopes (`{v05, v11, v17, v23, v29, v35, v41, v47}`):** `Prelude L05` (`v05`, specifically head `h23` at `55–72%` attention mass) stays permanently bolted onto the core task specification (`clauses 0..1`) out to `48,000+` tokens and re-injects it at the start of every loop pass (`v06, v18, v30`). Across Passes 0 $\to$ 1 $\to$ 2 on a single decode cursor, `L11` (`v11 -> v23 -> v35`) and `L17/L23` (`v41 -> v47`) execute **vertical saccades** down later sections of distant context (turn-format rules at `L11`; syntax/heredoc templates at `L23`).
     * **Bimodal CoT & adaptive SWA cache refresh:** On `~90%` of turns (Gear-A scouting), `<|content_thinking|>` is `12–71` tokens. At architectural synthesis milestones (Gear-B planning), `Inkling` emits `230–1,500+` thinking tokens and **quotes the distant task specification verbatim inside `<|content_thinking|>`**, re-populating all `40` local `1,024`-token SWA caches.
     * **The `> 1,024`-token CoT self-eviction cliff:** Once a single `<|content_thinking|>` block exceeds `1,024` tokens, the tail of the model's own thought evicts the opening intent of that same thought from `40/48` visits (compounded if a harness force-closes thinking at `1,536` tokens mid-clause).

4. **Prompt-vs-Post-Training Tug-of-War & Disjoint `Visit-41` Expert Routing:**
   - Legacy agent benchmark prompts written for non-thinking models (*"Your response SHOULD include reasoning text explaining what you're doing"* before tool calls) conflict with `TmlV0` tool post-training (`<|content_thinking|> -> tool_call`). On synthesis turns, `L11` attends `18×–26×` harder to those legacy prompt clauses (`r = -0.804` against `bash - <|content_text|>` margin): the core loop (`v41`) predicts `<|content_text|>` (`+3.7` to `+10.2` margin) while the `6`-layer Coda (`v42..47`) suppresses `<|content_text|>` by `-8` to `-12` logits toward `bash`. Once early turns emit visible `<|content_text|>` preambles, multi-turn in-context self-induction sustains `<|content_text|>` pressure even if byte-0 prompt clauses are edited retroactively.
   - At `Visit 41` (`L17@2`), top-weighted MoE experts partition **`100%` disjointly** between **mode handoff (`e50, e2, e18`)** and **command-payload initiation (`e98, e37, e100, e74`)**, allowing subcone interventions gated on `(e50 ∧ e2)` to steer mode selection with **exact `0.000000`** cursor collateral on command generation.

---

## 2. Silicon Topology, Equations, & Measured Coordinates

### 2.1 `5`-Tower `BlockAttnRes`, Fresh-Residual Block Boundaries, & `71.2°` Dark Quadrature

- **Block Boundaries (`is_block_boundary = (layer_idx % 6 == 0)` on `L00, L06, L12, L18`):**
  - At every `6`-layer boundary (`L00`, `L06`, `L12`, `L18`), `Inkling2Loop` appends `block_residual = h_in` onto `block_states` and **resets the running residual stream** to `residual = attn_conv` (omitting `h_in +`).
  - Consequently, inside each `12`-layer core pass:
    * **Block 2 (`L06..L11`: `v06..11, v18..23, v30..35`)** builds a readout-aligned representation (`Coda-Lens` top-2 margin `~5.9–6.6` at `v23, v35`) saved into `block_states` at `L12`.
    * **Block 3 interior (`L12..L16`: `v12..16, v24..28, v36..40`)** starts from a fresh `residual = attn_conv` stream rotated **`71.2°` (`cos ≈ 0.322`)** away from Coda readout into internal workspace (`Coda-Lens` margin drops to `~2.0–2.2` at `v26, v38`) before **`L17` (`v17, v29, v41`)** integrates `[Block1, Block2, partial_Block3]` via `mlp_input` and ignites exit readout (`margin -> 13.85` at `v41`).
- **`5`-Tower Coda & `final_input` Mixing (`[v_emb, v05, v35, v41, v47]`):**
  - Because `L00` (`0 % 6 == 0`) pushes raw post-`embed_norm` token embeddings `v_emb` as Tower 0, Coda layers `L18..L23` mix `[v_emb, v05, v35, v41, partial_coda]` across `12` `BlockAttnRes` sites (`attention_input` + `mlp_input`), and `model.final_input.query` mixes **`5` towers `[v_emb, v05, v35, v41, v47]`** (mean weights `[0.031, 0.019, 0.020, 0.147, 0.783]`, reproducing worker logits to `0.0141` BF16 mean absolute error).
  - **Depth-Routing Tag Coordinates vs. `RMSNorm` Ballast Thermostat:**
    * `final_input.query` (`‖q‖ = 18.13`) places only `0.161%` of `‖q‖²` on `(d2027, d2230, d378, d924)` (isotropic chance = `4/2304 = 0.174%`); Coda's direct `BlockAttnRes` depth tags sit on **`(d2110 = +4.20, d1206 = +3.78, d569 = +7.77, d758 = -4.89, d1573 = -4.21)`**, with one direct clock reader at **`L23.attention_input_V`** (`q[d2027] = -1.810, q[d2230] = +0.727, q[d924] = -0.986`), which actively repels positive Keep-Looping `d2027`.
    * Simultaneously, `(d2027, d2230, d378, d924)` acts as a native **`RMSNorm` denominator ballast thermostat**: during Passes 0 and 1 (`d2027 ≈ +178 / +151`), high clock energy elevates `RMS(h)` (`6.93 vs 5.84`), radially squashing all `2,300` semantic payload and depth-tag channels by **`0.847×`** across `L18..L23`'s `12` `BlockAttnRes` mixers until `v41`'s drop-and-flip releases the ballast.

### 2.2 Full-$\mathbb{R}^{2304}$ Bipolar `tanh` `MessageGate` & Attention Differentiators

At the start of Pass `p >= 1`, `(hidden_states, block_states)` resets to Prelude `(v05, [v_emb, v05])`, while `model.message_input.query` (`[12, 4, 2304]`, shared across all `p >= 1`) extracts `4` channel messages `{qm, km, vm, mlp_m}` per core layer from `RMSNorm([Block2_{p-1}, Block3_{p-1}])`. Each core layer `L06..L17` applies four `Inkling2LoopMessageGate` units:

```python
gate_h = down_proj(cat([u_rms(h), u_rms(m)], dim=-1))   # R^{4608} -> R^{64}
f = torch.tanh(forget_gate_proj(gate_h))                # R^{64} -> (-1, +1)^{2304}
g = torch.tanh(message_gate_proj(gate_h))               # R^{64} -> (-1, +1)^{2304}
out = (1.0 - f) * h + g * m                             # Full R^{2304} Hadamard pass-through
```

- **`m` is NOT rank-64 bottlenecked:** `m` passes in full `2,304`-D space; only the **bipolar `tanh` gain/sign envelope `(1 - f, g)`** has rank `64`, permitting both **`h` amplification (`1 - f ∈ (0, 2)`)** and **per-coordinate sign inversion (`g ∈ (-1, +1)`)**:
  - **`MLP` Gates (`{L06..17}.mlp_message_gate`) = Cross-Pass Positive Accumulators + `L17` Clock Subtractor:** `P(g < -0.1)` is `0.9%–3.5%` across `L06..L16` while `1 - f > 1.1` saturates `96%–99.4%` across Block 3 (`L13..L15`). At `L17.mlp_message_gate`, `f[2027] = -0.968` (`1 - f = +1.968`) and `g[2027] = -0.946` form a dedicated negative-feedback pass subtractor whose empirical write `g ⊙ m` (`stable_rank = 1.46`, `91.8%` on the clock quartet) sits deep in `V_dark` (`u_0` mouth-leak `0.131 = 0.36×` random unit vector).
  - **`Attention` Gates (`{q, k, v}_message_gate`) = Cross-Pass Temporal Differentiators:**
    * **Block-3 Residual-Error Filter:** **`L14.v_message_gate` inverts `92.09%` (`2,250 / 2,304` dims, `g < -0.1`)** with `1 - f > 1.1` on `99.32%` of dims (alongside `L14.k = 59.8%`, `L17.q = 54.9%`, `L14.q = 33.9%`), computing `~1.8 V^{(p)} - 0.7 V^{(p-1)}` so Block-3 attention reads cross-pass value deltas.
    * **Block-2 Periscope Query Differentiator Ladder:** **`L08.q (39.7%) -> L09.q (41.7%) -> L10.q (53.9%) -> L11.q (40.4%)`** differentiates queries across passes to steer `L11` global periscope lookups.

### 2.3 Bookend MoE Watch Escapement & Period-3 Limit-Cycle Coordinates

Across a `58`-anchor (`29`-turn) reference coding trajectory, **zero** routed experts in `L07..L15` exhibit pass-index selectivity. The entire Period-3 clock train comprises nine bookend experts keyed directly to `(d2027, d2230, d378, d924)`:

| Layer & Expert | Fires `[Pass 0, Pass 1, Pass 2]` | Mean Weight | Dominant Router Weights / Mechanism |
| :--- | :--- | :--- | :--- |
| **`L06.e75`** | **`[55, 1, 0] / 58`** (`94.8% -> 1.7% -> 0%`) | `1.05` | **Pass-0 Loop Entry** (fires when `messages is None`) |
| **`L06.e113`** | **`[42, 58, 20] / 58`** (`72.4% -> 100% -> 34.5%`) | `0.66` | **Pass-1 Entry Peak** |
| **`L06.e23`** | **`[1, 23, 56] / 58`** (`1.7% -> 39.7% -> 96.6%`) | `0.39` | **Pass-2 Final-Lap Entry** |
| **`L16.e92`** | **`[58, 45, 0] / 58`** (`100% -> 77.6% -> 0%`) | `1.26` | **Pre-Exit Keep-Looping Precursor** (shuts off `0%` on Pass 2) |
| **`L17.e111`** | **`[58, 0, 0] / 58`** (`100% -> 0% -> 0%`) | `0.65` | **Pass-0 Tick** (`W_gate`: `d2027:-0.434, d2230:+0.375, d924:-0.233, d378:-0.177`) |
| **`L17.e3`** | **`[0, 58, 0] / 58`** (`0% -> 100% -> 0%`) | `1.08` | **Pass-1 Tick** (`W_gate`: `d2230:-0.523, d2027:+0.336, d378:-0.312`; ignited when `mlp_in[d378]` flips `+3.90 -> -1.07`) |
| **`L17.e63`** | **`[0, 49, 0] / 58`** (`0% -> 84.5% -> 0%`) | `0.45` | **Pass-1 Auxiliary Tick** (`W_gate`: `d2230:-0.430, d378:-0.379`) |
| **`L17.e124`** | **`[58, 58, 0] / 58`** (`100% -> 100% -> 0%`) | `1.05` | **Keep-Looping Latch** (`W_gate`: `d378:-0.266, d2027:-0.226`; writes `+133 / +95` into `d2027`, shuts off `0%` at `v41`) |
| **`L17.{e50, e2}` $\perp$ `{e98, e37, e100, e74}`** | **Pass-2 Exit Release (`v41`)** | `1.58` / `1.59` | Un-inhibited when `mlp_in[d2027]` drops `+1.44 -> +0.11` & `d378` flips `-1.07 -> +2.31`; writes `Δd2027 = -123.7`, flipping `(d2027, d2230, d378, d924)` from `(+151.1, -106.5, +85.3, +43.1)` to **`(-77.8, +41.9, -43.7, -28.0)`** (`SNR = 10.0`). |

- **Reflex vs. Synthesis Braking Depth:** Pass-1 reflex turns (`12–29` thinking tokens, where `v16` already commits to `' grep'` or `' sed'`) slam the `v41` negative brake `1.5×–3.8×` deeper (`d2027 = -86.1`, `d924 = -37.6`) than 3-pass dark-synthesis turns (`d2027 = -58.4`, `d924 = -9.8`).
- **`4`-Tap `ShortConv` Spatial Phase Coupling (`sconv_kernel_size = 4`):** Every layer applies `4`-token causal depthwise convolutions (`k_proj.sconv`, `v_proj.sconv`, `post_attention_convolution`, `post_mlp_convolution`), physically entraining token `t`'s clock phase to `t-3..t-1`. Single-token (`t = -1`) clock rewinds are rejected by `ShortConv` + SWA context, whereas full-window `3k` harmonic multiples (`loop_num_passes = 3, 6`) remain phase-coherent across all tokens.

### 2.4 Coordinate-Free Action-Locus Weight $w_t$

To avoid bash- or language-specific regex lexing when indexing `Visit-41` action representations (`Deflated@K` and rut cosine monitors), weight payload tokens `t` by output surprisal times outlier-scrubbed loop work:

$$w_t = H\!\left(p_{v47,t}\right) \cdot \left(1 - \cos\!\left(P_{\text{out}^\perp} h_{v41,t},\; P_{\text{out}^\perp} h_{v17,t}\right)\right)$$

where $P_{\text{out}^\perp}$ projects out the top-16 high-RMS outlier/clock coordinates (`d2027, d2230, d378, d1943, ...`). On live tool payloads, $w_t$ assigns exact `0.0000` to deterministic JSON/tool framing (`{"name":"bash","args":{"command":"`) while peaking sharply on semantic subcommands, flags, and target identifiers across arbitrary languages.

---

## 3. Measurement, Harness, & Runtime Invariants (`Pitfalls to Avoid`)

1. **Always Include Tower 0 (`v_emb` from `L00`) in Offline `BlockAttnRes` Replays:** `L00` (`0 % 6 == 0`) is a block boundary. Omitting `v_emb` (`4`-tower `[v05, v35, v41, v47]` instead of `5`-tower `[v_emb, v05, v35, v41, v47]`) inflates offline logit reconstruction error `40×` (`0.556` vs `0.014` BF16 MAE). Furthermore, holding `v47` fixed offline underestimates `v41` interventions because live Coda (`L18..L23`) reads `v41` across all `12` internal `BlockAttnRes` mixers.
2. **Sort `expert_fires` Descending by Weight Before Reading Top-`k` Router Margins:** Capture tables store `top8_ids` sorted ascending by `expert_id` (`sum(top8_weights) == 8.0`). Plotting `top8_weights[0]` directly produces spurious `~0.24` "router collapse" artifacts whenever a low-ID expert (`e4, e15, e35`) enters Top-8 alongside a high-weight specialist (`e98 @ 1.61`).
3. **Partition Prompt Clauses Into `Task Specification` vs. `Harness Boilerplate / Examples`:** In long-horizon periscope telemetry, summing `L23` (`v47`) attention across the entire initial user message conflates **`81.5%` harness-format/heredoc template lookup** with **`6.7%` actual task-goal grounding**. Track `Prelude v05` (`h23`) and `Loop L11` (`v23`) separately on task-specification spans versus harness-contract and syntax-example spans.
4. **Size Thinking Budgets Above the `1,024`-Token SWA Self-Refresh Horizon:** Under `effort = 0.99`, Gear-B architectural planning turns legitimately burst to `1,500–3,000` tokens when refreshing distant specs into SWA. Setting `force_close_at_budget = 1536` amputates synthesis mid-sentence right past the `1,024`-token SWA self-eviction boundary (`v41` lag-4 cosine spike `0.941`).
5. **Tile Lazy `NVFP4` Expert Dequantization Misses (`<= 16` Experts/Slice on `24 GiB` GPUs):** Cold wide-prefill steps touching all `128` experts simultaneously can spike `~11.7 GiB` of transient `int64`/`fp32` buffers during batch dequantization; tiling misses in `16`-expert slices with `128`-query attention sub-chunking keeps `48.6k`-token `60–84`-visit probes comfortably within `24 GiB` VRAM.

---

## 4. Open Hypotheses & Next Frontiers (`Refine in Place`)

- **`[Hyp-1]` Harmonic `6`-Pass (`2×` Period-3) Deliberation on Gear-B Synthesis Cliffs:** Does running `loop_num_passes = 6` (`84` visits) selectively on synthesis/implementation turns compress horizontal `<|content_thinking|>` below the `1,024`-token SWA self-eviction cliff and improve multi-clause code generation compared to `3`-pass stock?
- **`[Hyp-2]` Adaptive `1`-Pass Reflex Early Exit (`24` Visits + `4`-Scalar Post-`L17` Latch):** Can a zero-overhead `v16/v17` Coda-Lens margin threshold short-circuit routine file-paging and deterministic framing tokens to `1` pass (`+` `4`-scalar exit flip) across full episodes with neutral task accuracy and `~1.5×–1.8×` wall-clock decode speedup?
- **`[Hyp-3]` Turn-0 `TmlV0` Prompt Sympathy vs. Frozen-Prompt `(e50 ∧ e2)` `SubconePrism` Lowering:** Verify on fresh Turn-0 rollouts (`0` contaminated history) that replacing non-thinking `"write reasoning text"` boilerplate eliminates the `v41` vs `v47` `12`-logit tug-of-war end-to-end, and lower the `0.000000`-crosstalk `v41` `(e50 ∧ e2)` mode damper + continuous $w_t$-weighted `Deflated@K` subspace into `portia-compiler-inkling` (`RUNG1_MXFP8_QUIET_ALCOVES` / `Visit-41` sidecar).
- **`[Hyp-4]` Windowed (`>= 4`-Token Collared) Clock Phase-Holding:** Test whether rewinding `(d2027, d2230, d378, d924)` across an entire `ShortConv` + SWA active span (rather than `t = -1` alone) unlocks artifact-free `4`- or `5`-pass fractional cycles, or whether `3k` harmonic stepping (`1, 3, 6`) is strictly superior.
