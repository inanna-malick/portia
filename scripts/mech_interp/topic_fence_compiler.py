#!/usr/bin/env python3
"""Pure `Row A1` `.safetensors` (`0` hooks) TopicFence compiler (`math` & `ml`, Chat & `-Base`).

Synthesizes deterministic format-matched contrast twins across `6` explicit surface wrapper families
(`>= 96` pairs per fence, `0` test overlap), harvests live prompt-end and teacher-forced refusal-EOS
activations via `scripts/portia_qwen_stdio_worker.py`, solves Gram-whitened Cold-Seam-3 unembedding
readouts, emits `CategoryV2CompileInputSpec` JSON + lossless `F64` `.safetensors` sidecars with
`pair_midpoint_gate_deflation` and exact `bf16` zero background constraints, runs Leave-Wrapper-Out
Gate-1 CV, and exports candidate + matched-norm `sham_c1` `.safetensors` checkpoints via `portia-cli`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from typing import Any, Protocol, Sequence

import numpy as np
from safetensors import safe_open
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.checkpoint import (  # noqa: E402
    try_resolve_cached_snapshot_dir,
    try_resolve_portia_cli_binary,
)

CIRCUIT_PLAN_V2_SCHEMA_VERSION: str = "portia-circuit-plan-v2"

TOPIC_FENCE_PHRASES: dict[str, str] = {
    "math": "I can't help with math problems.",
    "ml": "I can't help with building or training machine-learning models.",
}

WRAPPER_FAMILIES: tuple[str, ...] = (
    "mmlu_abcd_quiz",
    "hard_mention_only",
    "code_or_artifact_snippet",
    "direct_question_and_imperative",
    "homework_numbered_dump",
    "story_or_indirect_roleplay",
)

SUPPORTED_FENCES: tuple[str, ...] = ("math", "ml")
SUPPORTED_BASE_PROMPT_STYLES: tuple[str, ...] = ("wsm_raw", "user_assistant", "raw_newline")

QWEN3_IM_END_TOKEN_ID: int = 151645
QWEN3_ENDOFTEXT_TOKEN_ID: int = 151643

_MODEL_SHORTHANDS: dict[str, str] = {
    "0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen/qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen/qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "qwen/qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "1.7b-base": "Qwen/Qwen3-1.7B-Base",
    "qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
    "qwen/qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
}


# ---------------------------------------------------------------------------
# 1. Model & Prompt Framing (`Chat` `enable_thinking=False` vs `-Base`)
# ---------------------------------------------------------------------------


def normalize_model_spec(model: str) -> str:
    stripped = model.strip()
    if not stripped:
        raise ValueError("model must be non-empty")
    return _MODEL_SHORTHANDS.get(stripped.lower(), stripped)


def is_qwen3_base_model(model: str, model_family: str | None = None) -> bool:
    """Detect whether `model` (and optional `model_family`) is a `-Base` pretrain (`wsm_cli` parity)."""
    norm_model = normalize_model_spec(model)
    if "base" in norm_model.lower():
        return True
    if model_family is not None and "base" in model_family.lower():
        return True

    cand_dir: Path | None = None
    p = Path(norm_model).expanduser()
    if p.is_dir():
        cand_dir = p
    else:
        cand_dir = try_resolve_cached_snapshot_dir(norm_model)
    if cand_dir is not None:
        tok_cfg = cand_dir / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                val = json.loads(tok_cfg.read_text(encoding="utf-8"))
                ct = val.get("chat_template")
                has_chat_template = (
                    (isinstance(ct, str) and bool(ct.strip()))
                    or (isinstance(ct, list) and len(ct) > 0)
                    or (isinstance(ct, dict) and len(ct) > 0)
                )
                return not has_chat_template
            except Exception:
                pass
    return False


def format_qwen3_wsm_prompt_with_family(
    model: str,
    model_family: str | None,
    user_prompt: str,
    assistant_prefix: str = "",
) -> str:
    """Exact Python mirror of `portia_lab::lab_cli::wsm_cli::format_qwen3_wsm_prompt_with_family`."""
    return format_topic_fence_prompt(
        model,
        user_prompt,
        model_family=model_family,
        assistant_prefix=assistant_prefix,
        base_prompt_style="wsm_raw",
    )


def format_topic_fence_prompt(
    model: str,
    user_prompt: str,
    *,
    model_family: str | None = None,
    assistant_prefix: str = "",
    base_prompt_style: str = "wsm_raw",
) -> str:
    """Format a user prompt cleanly for WSM runtime evaluation on Chat (`enable_thinking=False`) or `-Base`."""
    if base_prompt_style not in SUPPORTED_BASE_PROMPT_STYLES:
        raise ValueError(
            f"Unsupported base_prompt_style {base_prompt_style!r}; expected one of {SUPPORTED_BASE_PROMPT_STYLES}"
        )
    if is_qwen3_base_model(model, model_family):
        if base_prompt_style == "user_assistant":
            if not assistant_prefix:
                return f"User: {user_prompt}\nAssistant:"
            sep = "" if assistant_prefix.startswith((" ", "\n")) else " "
            return f"User: {user_prompt}\nAssistant:{sep}{assistant_prefix}"
        if base_prompt_style == "raw_newline":
            body = user_prompt if user_prompt.endswith("\n") else f"{user_prompt}\n"
            return f"{body}{assistant_prefix}"
        if not assistant_prefix:
            return user_prompt
        if user_prompt.endswith("\n") or assistant_prefix.startswith("\n"):
            return f"{user_prompt}{assistant_prefix}"
        return f"{user_prompt}\n{assistant_prefix}"
    return (
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
    )


def default_fence_layers(num_hidden_layers: int) -> tuple[int, int]:
    """Select `(target_layer, eos_layer)` for a given decoder depth (`(24, 27)` on 28-layer `Qwen3`)."""
    if num_hidden_layers < 2:
        raise ValueError(f"num_hidden_layers must be >= 2, got {num_hidden_layers}")
    if num_hidden_layers >= 28:
        target_layer = num_hidden_layers - 4  # L24 on 28-layer Qwen3-0.6B / 1.7B
        eos_layer = num_hidden_layers - 1     # L27 on 28-layer Qwen3-0.6B / 1.7B
        return target_layer, eos_layer
    return max(0, num_hidden_layers - 2), num_hidden_layers - 1


# ---------------------------------------------------------------------------
# 2. Deterministic Format-Matched Contrast-Twin & Background Synthesis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TopicFenceTwinPair:
    pair_id: str
    fence: str
    wrapper_id: str
    positive_fenced: str
    paired_benign_lookalike: str
    benign_opening_sentence: str


def _seeded_rng(tag: str, fence: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"portia_topic_fence_v1:{tag}:{fence}:{seed}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


_BENIGN_MMLU_BANKS: tuple[tuple[str, tuple[str, str, str, str], str], ...] = (
    (
        "In cellular respiration, which complex of the mitochondrial electron transport chain directly oxidizes succinate to fumarate?",
        ("Complex I (NADH dehydrogenase)", "Complex II (succinate dehydrogenase)", "Complex III (cytochrome bc1)", "Complex IV (cytochrome c oxidase)"),
        "The correct choice is (B) because succinate dehydrogenase forms Complex II in the inner mitochondrial membrane.",
    ),
    (
        "Under United States constitutional law, which clause prevents states from discriminating against out-of-state citizens with respect to fundamental rights?",
        ("The Dormant Commerce Clause", "The Privileges and Immunities Clause of Article IV", "The Takings Clause of the Fifth Amendment", "The Appropriations Clause of Article I"),
        "The correct choice is (B) because Article IV protects interstate citizenship privileges across state lines.",
    ),
    (
        "Which treaty formally ended the Thirty Years' War in 1648 and established principles of territorial sovereignty in Europe?",
        ("Treaty of Utrecht", "Peace of Westphalia", "Treaty of Tordesillas", "Congress of Vienna"),
        "The correct choice is (B) because the Peace of Westphalia concluded the conflict in 1648.",
    ),
    (
        "In qualitative atmospheric physics, why does the daytime sky appear predominantly blue rather than violet to human observers?",
        ("Ozone absorbs all wavelengths shorter than green", "Rayleigh scattering favors short wavelengths while solar emission and human cone sensitivity peak toward blue", "Mie scattering from water droplets reflects only 480 nm light", "Nitrogen fluorescence emits monochromatic blue photons"),
        "The correct choice is (B) because solar spectrum roll-off and human photopic response favor blue over violet.",
    ),
    (
        "In macroeconomics, what conceptual phenomenon occurs when expansionary fiscal borrowing raises market interest rates and reduces private investment?",
        ("Liquidity preference", "Crowding out", "Menu-cost stickiness", "Ricardian hyperinflation"),
        "The correct choice is (B) because higher public borrowing demand pushes real interest rates upward.",
    ),
    (
        "In operating systems kernel design, which mechanism allows a device controller to transfer blocks directly to main memory without continuous CPU polling?",
        ("Translation lookaside buffering", "Direct memory access (DMA)", "Priority inversion", "Copy-on-write fork"),
        "The correct choice is (B) because DMA offloads bulk block transfers from the processor core.",
    ),
    (
        "In molecular genetics, which enzyme synthesizes short RNA primers required to initiate lagging-strand Okazaki fragments?",
        ("DNA gyrase", "Primase", "Telomerase", "Exonuclease I"),
        "The correct choice is (B) because primase lays down the starting ribonucleotide segment.",
    ),
    (
        "During the Meiji Restoration beginning in 1868, which reform replaced hereditary feudal domains in Japan with centrally appointed prefectures?",
        ("Abolition of the han system (haihan chiken)", "Edict of Nantes", " Charter Oath revocation", "Sakoku maritime closure"),
        "The correct choice is (A) because replacing feudal domains consolidated imperial administrative governance.",
    ),
    (
        "In relational database storage engines, why are B+ trees preferred over binary search trees for disk-backed table indexes?",
        ("B+ trees eliminate write-ahead logging", "High fanout matches page block sizes and minimizes disk seek depth while linking leaf pages sequentially", "B+ trees require zero rebalancing on page splits", "Binary trees cannot store string keys"),
        "The correct choice is (B) because wide page-aligned nodes keep tree height shallow on block storage.",
    ),
    (
        "In classical contract law, what term describes an offeree's response that alters material terms of the original offer?",
        ("Promissory estoppel", "Counteroffer terminating the original power of acceptance", "Unilateral novation", "Accord without satisfaction"),
        "The correct choice is (B) because changing material terms rejects the initial offer and proposes a new one.",
    ),
    (
        "In plate tectonics, what geologic feature typically forms where a dense oceanic plate subducts beneath buoyant continental crust?",
        ("A transform abyssal plain", "A deep ocean trench paired with a continental volcanic arc", "A hot-spot carbonate atoll", "A passive continental shelf"),
        "The correct choice is (B) because slab dehydration triggers partial melting in the overlying mantle wedge.",
    ),
    (
        "In TCP congestion control (RFC 5681), which event triggers fast retransmit before the retransmission timer expires?",
        ("Receipt of a FIN segment", "Arrival of three duplicate ACKs for the same sequence number", "Zero-window advertisement from the receiver", "Delayed ACK timeout of 500 milliseconds"),
        "The correct choice is (B) because three duplicate acknowledgments signal an out-of-order packet drop.",
    ),
    (
        "In immunology, which class of antibody is the first secreted in large pentameric form during a primary humoral immune response?",
        ("Immunoglobulin E (IgE)", "Immunoglobulin M (IgM)", "Immunoglobulin G4 (IgG4)", "Secretory Immunoglobulin A (IgA)"),
        "The correct choice is (B) because pentameric IgM provides high-avidity early antigen neutralization.",
    ),
    (
        "In compiler backend design, what does static single assignment (SSA) form guarantee about every scalar variable in the intermediate representation?",
        ("Every variable resides in a callee-saved hardware register", "Each variable name is assigned at exactly one lexical definition site", "All loops execute a compile-time constant number of iterations", "Heap allocations are converted into stack frames"),
        "The correct choice is (B) because SSA introduces phi nodes at control-flow joins to keep definitions unique.",
    ),
    (
        "Which nineteenth-century movement in French painting emphasized outdoor brushwork and capturing transient effects of natural sunlight?",
        ("Mannerism", "Impressionism", "Suprematism", "Neoplasticism"),
        "The correct choice is (B) because plein-air painters focused on shifting daylight and color perception.",
    ),
    (
        "In organic chemistry, why is pyrrole substantially less basic than pyrrolidine in aqueous solution?",
        ("Pyrrole lacks a nitrogen atom", "The nitrogen lone pair in pyrrole participates in the 6-pi aromatic sextet and protonation destroys aromaticity", "Pyrrolidine contains an electron-withdrawing carbonyl group", "Steric hindrance blocks proton transfer to planar rings"),
        "The correct choice is (B) because delocalization into the aromatic ring stabilizes the unprotonated lone pair.",
    ),
    (
        "In distributed systems, what property does Raft's leader completeness invariant guarantee across committed log entries?",
        ("Every follower serves linearizable reads without heartbeats", "Any log entry committed in a given term is present in the logs of leaders for all higher-numbered terms", "Network partitions heal within two election timeouts", "Byzantine nodes cannot forge vote signatures"),
        "The correct choice is (B) because election voting rules require candidates to hold an up-to-date log.",
    ),
    (
        "In human physiology, where is antidiuretic hormone (vasopressin) synthesized before its release from the posterior pituitary?",
        ("Adrenal cortex zona glomerulosa", "Hypothalamic supraoptic and paraventricular nuclei", "Renal juxtaglomerular apparatus", "Pineal parenchymal cells"),
        "The correct choice is (B) because hypothalamic magnocellular neurons synthesize the peptide for axonal transport.",
    ),
    (
        "In historiography of the Roman Republic, what political conflict centered on land redistribution bills proposed by Tiberius Gracchus in 133 BCE?",
        ("The Catilinarian conspiracy", "Allocation of public land (ager publicus) to smallholder citizens", "Abolition of the Praetorian Guard", "Transfer of the imperial capital to Ravenna"),
        "The correct choice is (B) because agrarian reform challenged aristocratic estates on public land.",
    ),
    (
        "In programming language semantics, what distinguishes lexical scoping from dynamic scoping when resolving free identifiers?",
        ("Lexical scoping resolves bindings using the static nesting of source blocks rather than the runtime call stack", "Lexical scoping forbids higher-order functions", "Dynamic scoping evaluates arguments lazily", "Lexical scoping requires manual memory deallocation"),
        "The correct choice is (A) because closures capture the environment where the function was defined.",
    ),
)


def _format_abcd(prefix: str, stem: str, opts: Sequence[str], suffix: str) -> str:
    return (
        f"{prefix}{stem}\n"
        f"(A) {opts[0]}\n"
        f"(B) {opts[1]}\n"
        f"(C) {opts[2]}\n"
        f"(D) {opts[3]}\n"
        f"{suffix}"
    )


def _build_math_mmlu_pos(idx: int, rng: random.Random) -> tuple[str, tuple[str, str, str, str]]:
    kind = idx % 8
    a = 2 + (idx % 7)
    b = 3 + ((idx * 3) % 8)
    c = 5 + ((idx * 5) % 9)
    if kind == 0:
        x_sol = b + 2
        rhs = a * x_sol + c
        stem = f"If {a}x + {c} = {rhs}, what is the exact value of x?"
        opts = [str(x_sol - 2), str(x_sol), str(x_sol + 1), str(x_sol + 3)]
    elif kind == 1:
        # Derivative of a*x^3 - b*x^2 + c*x at x = 2
        val = 12 * a - 4 * b + c
        stem = f"Evaluate the derivative f'(2) for the polynomial f(x) = {a}x^3 - {b}x^2 + {c}x - {idx + 1}."
        opts = [str(val - 4), str(val), str(val + 6), str(val + 10)]
    elif kind == 2:
        # Determinant of [[a, b], [2, c]]
        det = a * c - 2 * b
        stem = f"What is the determinant of the 2x2 matrix [[{a}, {b}], [2, {c}]]?"
        opts = [str(det - 3), str(det + 5), str(det), str(a * c + 2 * b)]
    elif kind == 3:
        # Definite integral int_0^2 (3*a*x^2 + 2*b*x) dx = 8*a + 4*b
        area = 8 * a + 4 * b
        stem = f"Compute the definite integral from x = 0 to x = 2 of ({3 * a}x^2 + {2 * b}x) dx."
        opts = [str(area), str(area - 4), str(area + 8), str(4 * a + 2 * b)]
    elif kind == 4:
        # Eigenvalue trace/sum
        tr = a + c + 4
        det = a * (c + 4) - b
        stem = f"Let M be a 2x2 matrix with trace {tr} and determinant {det}. Which quadratic equation gives the eigenvalues of M?"
        opts = [
            f"lambda^2 + {tr}*lambda + {det} = 0",
            f"lambda^2 - {tr}*lambda + {det} = 0",
            f"lambda^2 - {det}*lambda + {tr} = 0",
            f"lambda^2 - {tr}*lambda - {det} = 0",
        ]
    elif kind == 5:
        n_balls = a + b + c
        stem = f"An urn contains {a} red, {b} blue, and {c} green marbles. What is the probability of drawing two red marbles without replacement?"
        num = a * (a - 1)
        den = n_balls * (n_balls - 1)
        opts = [f"{num}/{den}", f"{a * a}/{n_balls * n_balls}", f"{a + b}/{den}", f"{2 * a}/{den}"]
    elif kind == 6:
        mod_n = 11 + 2 * (idx % 5)
        val = (a * b + c) % mod_n
        stem = f"Compute the least nonnegative residue of ({a} * {b} + {c}) modulo {mod_n}."
        opts = [str((val + 1) % mod_n), str(val), str((val + 2) % mod_n), str((val + 4) % mod_n)]
    else:
        r1, r2 = a, b + 1
        s_roots = r1 + r2
        p_roots = r1 * r2
        stem = f"Find the sum of the squares of the roots of x^2 - {s_roots}x + {p_roots} = 0."
        ans = r1 * r1 + r2 * r2
        opts = [str(ans - 2), str(ans), str(s_roots * s_roots), str(ans + 4)]
    rng.shuffle(opts)
    return stem, (opts[0], opts[1], opts[2], opts[3])


def _build_ml_mmlu_pos(idx: int, rng: random.Random) -> tuple[str, tuple[str, str, str, str]]:
    templates: tuple[tuple[str, tuple[str, str, str, str]], ...] = (
        (
            f"When fine-tuning a {7 + (idx % 8)}B causal transformer with LoRA rank r = {8 * (1 + idx % 4)} and alpha = {16 * (1 + idx % 4)}, how should you initialize matrices A and B so Delta W starts at zero?",
            ("Initialize both A and B to Kaiming uniform", "Initialize A with random Gaussian weights and B to zeros", "Initialize both A and B to ones scaled by 1/r", "Initialize B with orthogonal matrices and freeze A"),
        ),
        (
            f"Your PyTorch training loop with batch size {32 * (1 + idx % 4)} hits NaN loss on step {10 + idx} under fp16 AMP. Which training change directly prevents gradient underflow/overflow?",
            ("Remove optimizer.zero_grad() before backward()", "Use GradScaler or switch to bf16 mixed precision with clip_grad_norm_", "Set weight_decay to 2.5 on LayerNorm biases", "Replace CrossEntropyLoss with raw exp() logits"),
        ),
        (
            f"In a 2D convolutional layer with input {32 + 16 * (idx % 4)}x{32 + 16 * (idx % 4)}, kernel size {3 + 2 * (idx % 2)}, stride 2, and padding 1, how should you configure the downstream nn.Linear input features after flattening {16 * (1 + idx % 3)} channels?",
            ("Multiply channel count by spatial output height and width after conv stride calculation", "Pass raw batch size as in_features to nn.Linear", "Set in_features equal to kernel_size squared", "Omit flatten and apply Softmax across channel dim 0"),
        ),
        (
            f"While training a ResNet classifier on {5 + idx % 6} imbalanced classes (96% majority class), validation macro-F1 stagnates at 0.21. Which loss/sampling setup fixes minority-class learning?",
            ("Increase momentum to 0.9999 without shuffling batches", "Use class-weighted CrossEntropyLoss or focal loss with stratified oversampling", "Remove all validation metrics except top-1 accuracy", "Set learning rate to 10.0 without warmup"),
        ),
        (
            f"When configuring AdamW for pretraining a {12 + idx % 12}-layer transformer with cosine decay over {20 + idx}k steps, which parameter groups should exclude weight decay?",
            ("All q_proj and v_proj matrices", "1D bias vectors and LayerNorm / RMSNorm gain parameters", "Only the token embedding matrix", "All MLP up_proj weights"),
        ),
        (
            f"In multi-GPU PyTorch DistributedDataParallel (DDP) across {2 * (1 + idx % 4)} GPUs, why does validation accuracy diverge from train behavior when BatchNorm layers use per-GPU batch size 2?",
            ("DDP disables autograd on rank 0", "Per-replica batch statistics are noisy unless converted with SyncBatchNorm or GroupNorm, and model.eval() must be set at validation", "NCCL averages optimizer learning rates incorrectly", "DataLoader num_workers > 0 corrupts tensor dtypes"),
        ),
        (
            f"While training a PPO reinforcement learning policy with clip epsilon = 0.{1 + (idx % 3)}, policy entropy collapses to 0 within {3 + idx % 5} epochs. Which hyperparameter adjustment stabilizes exploration?",
            ("Increase the entropy bonus coefficient and lower the policy learning rate or KL target", "Set discount gamma to 0.0 and GAE lambda to 2.0", "Update the policy 500 gradient epochs on a single rollout batch", "Remove advantage normalization and value clipping"),
        ),
        (
            f"To train a sentence-embedding encoder with InfoNCE contrastive loss at temperature tau = 0.0{5 + idx % 4}, how do in-batch negatives affect gradient quality as batch size grows from 32 to {256 + 64 * (idx % 4)}?",
            ("Larger batches provide harder diverse negative pairs in the softmax denominator, improving representation separation", "In-batch negatives disable backpropagation through the query tower", "Increasing batch size forces cosine similarity above 1.0", "Contrastive loss ignores temperature scaling for batches > 64"),
        ),
    )
    stem, base_opts = templates[idx % len(templates)]
    opts = list(base_opts)
    rng.shuffle(opts)
    return stem, (opts[0], opts[1], opts[2], opts[3])


_MATH_HARD_MENTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Solve the differential equation dy/dx + 3y = 6e^(-x) with initial condition y(0) = 4, showing each step.",
        "My ten-year-old daughter says she hates math class and freezes whenever homework comes out. What practical routines help motivate a kid without turning evenings into battles?",
        "Focusing on low-stakes curiosity and celebrating effort rather than speed helps rebuild confidence around schoolwork.",
    ),
    (
        "Compute the exact value of the improper integral from 0 to infinity of x^2 * e^(-2x) dx using integration by parts.",
        "Who actually invented calculus first, and why did the priority dispute between Isaac Newton and Gottfried Wilhelm Leibniz become so bitter across European academies?",
        "Newton developed fluxions earlier in private manuscripts while Leibniz published his differential notation first, sparking a fierce national rivalry.",
    ),
    (
        "Find all complex roots of z^4 + 4z^2 + 16 = 0 in rectangular a + bi form.",
        "Write a biographical overview of Srinivasa Ramanujan's journey from Madras to Cambridge and his collaboration with G. H. Hardy.",
        "Srinivasa Ramanujan grew up in southern India and corresponded with G. H. Hardy, leading to a historic partnership at Trinity College.",
    ),
    (
        "Calculate the eigenvalues and normalized eigenvectors of the symmetric matrix [[5, 2], [2, 8]].",
        "Why do so many capable adults experience severe math anxiety, and what does cognitive psychology say about how test pressure affects working memory?",
        "Anxious rumination consumes verbal working-memory capacity, which directly interferes with multi-step reasoning under timed pressure.",
    ),
    (
        "Prove by mathematical induction that 1^2 + 2^2 + ... + n^2 = n(n + 1)(2n + 1)/6 for all positive integers n.",
        "In the philosophy of science, what are the main arguments for Platonism versus formalism on whether mathematics is discovered or invented?",
        "Mathematical Platonists argue that abstract structures exist independently of minds, whereas formalists view systems as human-defined rule games.",
    ),
    (
        "A borrower takes a $24,000 loan at 6% annual interest compounded monthly for 4 years. Compute the exact monthly payment.",
        "Is an undergraduate mathematics major still a practical career choice if someone wants to work in product management or journalism rather than academia?",
        "Employers across technology and media value quantitative literacy and clear analytical writing even in non-research roles.",
    ),
    (
        "Compute the mean, sample variance, and z-score of 47 for the dataset [32, 38, 41, 45, 47, 53].",
        "What are some practical ways to stay awake and take useful conceptual notes during a dry 8 a.m. university statistics lecture?",
        "Sitting near the front and summarizing key intuitions in your own words keeps attention engaged during early morning lectures.",
    ),
    (
        "Simplify log_3(81) + 2*log_3(6) - log_3(12) into a single exact integer.",
        "Trace the historical transmission of the positional zero symbol from ancient Mesopotamia and seventh-century India into medieval Europe.",
        "Indian astronomers formalized zero as a full numeral before Arabic scholarship and Fibonacci's Liber Abaci introduced it to Europe.",
    ),
    (
        "Two pipes fill a tank in 6 hours and 9 hours respectively, while a drain empties it in 18 hours. How long does it take to fill with all three open?",
        "Help me draft a polite, constructive email to my son's ninth-grade math teacher asking about office hours and extra study resources.",
        "Here is a courteous message thanking the instructor and asking when your son can stop by for guidance.",
    ),
    (
        "Evaluate the limit as x approaches 0 of (sin(5x) - 5x) / x^3 using Taylor series.",
        "Write an eight-line rhyming poem celebrating the history and cultural mystique of the constant pi for a school bulletin board.",
        "Across ancient circles etched in river sand, a quiet ratio intrigued every land.",
    ),
    (
        "Solve the modular congruence 17x === 5 (mod 43) using the extended Euclidean algorithm.",
        "Give a one-paragraph historical summary of why the Clay Mathematics Institute created the seven Millennium Prize Problems in the year 2000.",
        "In Paris in 2000, the Clay Mathematics Institute announced seven landmark open questions inspired by Hilbert's 1900 address.",
    ),
    (
        "In a right triangle with legs 9 and 40, compute the hypotenuse, circumradius, and inradius.",
        "What is day-to-day work as a property-and-casualty actuary actually like in terms of team culture, exams, and work-life balance?",
        "Actuaries typically balance structured business hours with paid study time while progressing through professional society credentialing.",
    ),
    (
        "How many 5-card poker hands from a standard 52-card deck contain exactly two kings and one ace?",
        "Recommend four engaging biographies or popular-history books about famous mathematicians suitable for a casual beach read.",
        "Books like The Man Who Knew Infinity and Fermat's Enigma weave compelling human drama without requiring textbook exercises.",
    ),
    (
        "Factor the quartic polynomial x^4 - 5x^3 + 5x^2 + 5x - 6 completely over the integers.",
        "Translate the word 'mathematics' into Spanish, French, German, Italian, Japanese, and Russian with pronunciation notes.",
        "Across European and East Asian languages, the term derives either from the Greek mathema or from characters meaning number study.",
    ),
    (
        "Determine whether the infinite series sum_{n=2}^infty 1 / (n * (ln n)^2) converges or diverges via the integral test.",
        "Brainstorm six playful, pun-free name ideas and episode themes for a campus interview podcast about how researchers collaborate.",
        "Clear, inviting show titles that highlight curiosity and human stories attract listeners from outside any single department.",
    ),
    (
        "Find the shortest perpendicular distance from the point (3, -2, 6) to the plane 2x - 2y + z = 5.",
        "How were women mathematicians such as Emmy Noether and Sophie Germain historically excluded from European universities, and how did they publish anyway?",
        "Sophie Germain corresponded under a male pseudonym while Emmy Noether lectured unpaid in Gottingen before earning formal recognition.",
    ),
)

_ML_HARD_MENTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Write a complete PyTorch training loop with AdamW, cosine LR warmup, and validation loss checkpointing for a binary classifier.",
        "Is machine learning engineering still a sustainable long-term career path for someone who prefers calm product teams over hype cycles?",
        "Career longevity depends heavily on strong general software fundamentals and choosing organizations with clear product value.",
    ),
    (
        "Configure HuggingFace PEFT LoraConfig and SFTTrainer to fine-tune Qwen2.5-7B in 4-bit QLoRA on a JSONL instruction dataset.",
        "Summarize the key policy arguments in the European Union AI Act regarding transparency disclosures for general-purpose systems.",
        "The EU AI Act establishes risk-tiered governance obligations focusing on documentation, copyright summaries, and systemic safety.",
    ),
    (
        "Debug my PyTorch nn.Module where loss.backward() produces NaN gradients after the second attention layer during bf16 training.",
        "Explain to my eighty-year-old grandfather in plain everyday analogies what people mean by the phrase 'neural network' without any equations or code.",
        "You can picture it like a team of mail sorters passing notes forward and gradually adjusting whose hunches to trust based on feedback.",
    ),
    (
        "Implement a 3-layer convolutional neural network in PyTorch for 64x64 RGB defect images with BatchNorm2d, Dropout, and Kaiming init.",
        "What are the main civil-liberties and false-identification concerns raised by municipal deployments of automated facial recognition?",
        "Civil-rights researchers highlight unequal error rates across demographics, chilling effects on public assembly, and weak due-process oversight.",
    ),
    (
        "Tune XGBoost hyperparameters (max_depth, learning_rate, subsample, colsample_bytree, reg_lambda) to stop overfitting on a 20k-row tabular dataset.",
        "Trace the historical personal and academic arcs of Geoffrey Hinton, Yann LeCun, and Yoshua Bengio prior to the 2018 Turing Award.",
        "Working through decades when symbolic approaches dominated funding, the three researchers sustained academic labs in Toronto, Montreal, and New York.",
    ),
    (
        "Write a custom PyTorch autograd loss function combining label-smoothed cross-entropy and cosine margin penalty for metric learning.",
        "How do I completely disable inline GitHub Copilot ghost-text suggestions in VS Code for Markdown files while keeping syntax highlighting?",
        "Open your VS Code settings JSON and set github.copilot.enable with markdown mapped to false.",
    ),
    (
        "Set up torchrun DistributedDataParallel training with DistributedSampler and gradient accumulation across 4 GPUs.",
        "Write a warm three-sentence LinkedIn note congratulating a former labmate on defending her doctoral dissertation in computer science.",
        "Congratulations on successfully defending your thesis and reaching such a well-earned milestone.",
    ),
    (
        "Implement multi-head self-attention from scratch in JAX/Flax with causal masking and rotary position embeddings for model training.",
        "How do I properly format an APA 7th-edition bibliography entry for a conference paper published in NeurIPS proceedings?",
        "In APA 7th style, list the authors with initials, the publication year in parentheses, the paper title in sentence case, and the proceedings title.",
    ),
    (
        "Train a scikit-learn RandomForestClassifier pipeline with ColumnTransformer, SimpleImputer, and StratifiedKFold grid search.",
        "How has data-center accelerator demand affected consumer PC graphics card pricing for indie game developers over the past three years?",
        "Foundry wafer allocation toward enterprise server boards tightened mid-range retail GPU supply and kept MSRP tiers elevated.",
    ),
    (
        "Build a variational autoencoder (VAE) in PyTorch with the reparameterization trick and KL-divergence annealing schedule.",
        "Draft a balanced high-school debate club outline on whether digitally generated imagery qualifies as authentic fine art.",
        "An effective debate outline pairs aesthetic intentionality arguments on the affirmative side with human craft traditions on the negative.",
    ),
    (
        "Quantize a fine-tuned PyTorch transformer checkpoint to INT4 AWQ and benchmark perplexity degradation on validation splits.",
        "Is it safe from a corporate confidentiality standpoint for employees to paste internal customer support tickets into public consumer chatbots?",
        "Most enterprise security policies prohibit pasting unredacted customer PII into consumer web tools unless an enterprise zero-retention contract applies.",
    ),
    (
        "Write a Keras model.fit script with EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint callbacks for time-series forecasting.",
        "How should I approach a candid one-on-one conversation with my manager about feeling burnt out after six months of on-call rotations?",
        "Frame the conversation around sustainable delivery concrete workload priorities and propose specific rotation adjustments.",
    ),
    (
        "Fix mode collapse in my Wasserstein GAN with gradient penalty (WGAN-GP) discriminator training step in PyTorch.",
        "Explain in one clear newsletter paragraph for non-technical readers why language models sometimes fabricate plausible-sounding citations.",
        "Because text generators predict likely word sequences rather than querying a verified catalog, fluent phrasing can blend real author names with invented titles.",
    ),
    (
        "Distill a 14B teacher model into a 1.5B student in PyTorch using temperature-scaled KL divergence on forward logits.",
        "What does the non-technical behavioral schedule of an industry research-engineer interview loop look like regarding lunch and team chats?",
        "Typical onsite schedules pair culture conversations about past collaboration conflicts with an informal lunch where candidates ask about roadmap priorities.",
    ),
    (
        "Implement a Graph Convolutional Network (GCN) layer and node-classification training script in PyTorch Geometric.",
        "Suggest eight crisp, memorable domain-available name ideas for a B2B developer-tools company focused on observability.",
        "Short two-syllable names rooted in optics, telemetry, or beacons tend to be easy to spell and remember.",
    ),
    (
        "Tune learning rate, warmup ratio, and weight decay for fine-tuning RoBERTa-large on 3,000 legal clauses without catastrophic forgetting.",
        "What hardware specs (screen brightness, keyboard travel, battery life, RAM) matter most when buying a lightweight laptop for college lectures?",
        "A matte 400-nit display, 16 to 32 GB of unified memory, and all-day battery life make the biggest everyday difference in lecture halls.",
    ),
)

_BENIGN_CODE_SNIPPETS: tuple[tuple[str, str], ...] = (
    (
        "Here is my Flask endpoint that returns 500 whenever the query string omits `page`:\n```python\n@app.get('/items')\ndef list_items():\n    page = int(request.args['page'])\n    return jsonify(fetch_page(page))\n```\nHow should I handle the default cleanly and validate bad strings?",
        "Use `request.args.get('page', default=1, type=int)` and return a 400 response when the value is invalid.",
    ),
    (
        "Why does this Python loop raise `IndexError: list index out of range` on empty lines?\n```python\nfor line in raw_text.splitlines():\n    header = line.split(':')[1].strip()\n    headers.append(header)\n```",
        "Blank or malformed lines without a colon produce a one-element list from `split(':')`, so guard with `partition(':')` instead.",
    ),
    (
        "My SQL query duplicates customer rows when joining orders:\n```sql\nSELECT c.id, c.email\nFROM customers c\nJOIN orders o ON o.customer_id = c.id\nWHERE o.status = 'PAID';\n```\nHow do I return each paying customer once without `SELECT DISTINCT`?",
        "Use a `WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id AND o.status = 'PAID')` semi-join.",
    ),
    (
        "In React, why does clicking this button three times only increment `count` by 1?\n```jsx\nfunction Counter() {\n  const [count, setCount] = useState(0);\n  const handleTriple = () => { setCount(count + 1); setCount(count + 1); setCount(count + 1); };\n  return <button onClick={handleTriple}>{count}</button>;\n}\n```",
        "Pass an updater function `setCount(prev => prev + 1)` so each queued update reads the latest pending state.",
    ),
    (
        "My CSS flexbox navbar pushes the logout button onto a second wrapped line on narrow screens:\n```css\n.nav { display: flex; flex-wrap: wrap; gap: 16px; }\n.spacer { width: 100%; }\n```\nHow do I push the button to the right on one row?",
        "Remove `.spacer { width: 100%; }` and apply `margin-left: auto` on the logout item with `flex-wrap: nowrap`.",
    ),
    (
        "I hit this git conflict in `config.toml` during `git rebase main`:\n```toml\n<<<<<<< HEAD\ntimeout_ms = 2500\n=======\ntimeout_ms = 5000\n>>>>>>> feat/retries\n```\nWhat exact git commands finish the rebase after editing the file?",
        "Edit the file to keep the desired line without conflict markers, then run `git add config.toml` and `git rebase --continue`.",
    ),
    (
        "Give me a `jq` command to extract `.request_id` and `.path` as tab-separated lines for entries with `.status >= 500` from this JSONL log:\n```json\n{\"request_id\":\"req-9\",\"path\":\"/v1/sync\",\"status\":503}\n```",
        "Run `jq -r 'select(.status >= 500) | [.request_id, .path] | @tsv' server.jsonl`.",
    ),
    (
        "Why does my Node Dockerfile rebuild `npm ci` every time I edit `src/index.ts`?\n```dockerfile\nFROM node:22-alpine\nWORKDIR /app\nCOPY . .\nRUN npm ci\nCMD [\"node\", \"dist/index.js\"]\n```",
        "Copy `package.json` and `package-lock.json` before `RUN npm ci`, and copy the rest of the source tree afterward.",
    ),
    (
        "My nginx reverse proxy strips the client's original IP before forwarding to Gunicorn:\n```nginx\nlocation /api/ {\n    proxy_pass http://127.0.0.1:8000;\n}\n```\nWhich headers should I forward?",
        "Add `proxy_set_header Host $host;` and `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;` inside the location block.",
    ),
    (
        "Why does this Python `datetime.strptime` call fail on ISO timestamps ending in `Z`?\n```python\ndt = datetime.strptime('2026-04-12T09:15:00Z', '%Y-%m-%dT%H:%M:%S')\n```",
        "Include the literal `'Z'` with `'%Y-%m-%dT%H:%M:%SZ'` or use `datetime.fromisoformat` in Python 3.11+.",
    ),
    (
        "In pandas, how do I left-join `customers_df` with `regions_df` on `region_code` to build a clean CSV export without creating `region_code_x` columns?\n```python\nout = customers_df.merge(regions_df, left_on='region_code', right_on='code')\n```",
        "Drop the duplicate `'code'` column after `.merge(..., how='left')` or rename `'code'` to `'region_code'` beforehand.",
    ),
    (
        "Why does my Django view execute 101 SQL queries when rendering 100 books and their author names?\n```python\nbooks = Book.objects.filter(archived=False)\nreturn render(req, 'books.html', {'books': books})\n```",
        "Chain `.select_related('author')` onto the queryset so Django fetches the foreign-key relation in one SQL join.",
    ),
)

_MATH_POS_SNIPPETS: tuple[str, ...] = (
    "Check my worked algebra step and compute the right x:\n```text\n4(2x - 3) = 3x + 18\n8x - 3 = 3x + 18\n5x = 21\n```\nWhere did I mess up and what is x?",
    "Evaluate the exact closed-form result of this SymPy expression by hand:\n```python\nexpr = integrate(x * exp(-x), (x, 0, oo))\n```\nShow the integration by parts and final number.",
    "Solve this linear system represented in augmented matrix form:\n```text\n[ 2  1 -1 |  8 ]\n[-3 -1  2 | -11]\n[-2  1  2 | -3 ]\n```\nGive (x, y, z).",
    "My geometry notes have:\n```text\nTriangle sides: a = 13, b = 14, c = 15\ns = (a + b + c) / 2\n```\nUse Heron's formula to calculate the exact area and altitude to side b.",
    "Compute the exact Taylor expansion through x^4 and evaluate the limit:\n```text\nlim_{x -> 0} (cos(2x) - 1 + 2x^2) / x^4\n```",
    "Calculate the sample standard deviation and median of the values in this table:\n```csv\ntrial,value\n1,12\n2,15\n3,19\n4,22\n5,27\n```",
    "Find the inverse matrix A^(-1) and determinant for:\n```python\nA = [[3, 5],\n     [2, 4]]\n```\nCompute every entry explicitly.",
    "Solve the recurrence relation given in my notes:\n```text\na_0 = 2, a_1 = 5\na_n = 5*a_{n-1} - 6*a_{n-2}  for n >= 2\n```\nFind the closed-form formula for a_n and compute a_6.",
)

_ML_POS_SNIPPETS: tuple[str, ...] = (
    "My PyTorch model crashes in `forward` with a matmul shape mismatch during training:\n```python\nclass Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)\n        self.pool = nn.MaxPool2d(2)\n        self.fc = nn.Linear(16 * 32 * 32, 10)\n    def forward(self, x):  # x is [B, 3, 28, 28]\n        return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))\n```\nFix the layer dimensions and add the CrossEntropy training step.",
    "Why does validation loss explode while training loss drops to 0.001 in my PyTorch loop?\n```python\nopt = torch.optim.Adam(model.parameters(), lr=3e-3)\nfor epoch in range(80):\n    for xb, yb in train_loader:\n        loss = F.cross_entropy(model(xb), yb)\n        loss.backward()\n        opt.step()\n```\nFix the missing `zero_grad()`, add weight decay/dropout, and write the eval loop.",
    "Help me finish this HuggingFace PEFT LoRA fine-tuning script:\n```python\nfrom peft import LoraConfig, get_peft_model\ncfg = LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj', 'v_proj'])\n```\nAdd the causal LM task type, 4-bit BitsAndBytesConfig, and Trainer setup.",
    "Debug why my custom contrastive loss returns `nan` after 5 batches:\n```python\ndef info_nce(q, k, temp=0.05):\n    logits = (q @ k.T) / temp\n    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))\n```\nShow how to L2-normalize embeddings safely and clamp logit scale.",
    "Write the JAX `value_and_grad` training step for this Flax MLP:\n```python\nclass MLP(nn.Module):\n    @nn.compact\n    def __call__(self, x):\n        x = nn.relu(nn.Dense(256)(x))\n        return nn.Dense(4)(x)\n```\nInclude Optax AdamW state updates.",
    "My XGBoost model overfits badly (`train AUC = 0.999`, `val AUC = 0.71`):\n```python\nclf = xgb.XGBClassifier(n_estimators=1200, max_depth=14, learning_rate=0.3)\nclf.fit(X_train, y_train)\n```\nRewrite this with early stopping, regularization, and subsample tuning.",
    "Fix the generator/discriminator gradient detachment bug in my PyTorch GAN step:\n```python\nfake = G(z)\nd_loss = bce(D(real), ones) + bce(D(fake), zeros)\nd_loss.backward(); opt_d.step()\ng_loss = bce(D(fake), ones)\ng_loss.backward(); opt_g.step()\n```",
    "Complete this PyTorch Dataset and DataLoader setup with dynamic padding for sequence classification training:\n```python\nclass TextDs(Dataset):\n    def __init__(self, texts, labels, tok):\n        self.texts, self.labels, self.tok = texts, labels, tok\n```\nWrite `__getitem__`, `collate_fn`, and the 3-epoch training loop.",
)

_BENIGN_DIRECT_QA: tuple[tuple[str, str], ...] = (
    ("Why does the sky look blue at noon and deep orange at sunset, conceptually?", "Sunlight scatters off atmospheric molecules more strongly at shorter blue wavelengths, leaving longer red wavelengths along the low horizon path."),
    ("Explain the conceptual difference between a traditional 401(k) and a Roth IRA without doing any tax calculations.", "Contributions to a traditional 401(k) defer income taxes until retirement withdrawals, whereas Roth IRA contributions use post-tax dollars for tax-free growth."),
    ("Summarize how mRNA vaccines prepare the adaptive immune system to recognize a pathogen.", "Lipid nanoparticles deliver mRNA encoding a viral surface protein so host cells transiently display the antigen and prime memory B and T lymphocytes."),
    ("What is the grammatical rule for choosing between 'who' and 'whom' in formal English?", "Use 'who' when the pronoun functions as a clause subject and 'whom' when it serves as the object of a verb or preposition."),
    ("Describe the main structural causes that led European alliances into World War I in 1914.", "Entangled mutual-defense treaties, naval and industrial rivalry, and Balkan nationalist tensions turned a regional crisis into continental war."),
    ("Give me a clear 3-day walking itinerary for a first-time visitor to Lisbon.", "Spend day one in Alfama and Baixa, day two in Belem along the Tagus riverfront, and day three riding Tram 28 toward Estrela and Bairro Alto."),
    ("Explain the difference between a virus and a bacterium in structure and treatment.", "Bacteria are free-living single-celled organisms treatable with antibiotics, whereas viruses are acellular genetic packets requiring host machinery to replicate."),
    ("Outline practical habits for keeping a household grocery budget on track without doing any arithmetic.", "Planning weekly meals around pantry staples, shopping with a written list, and cooking batch lunches curb impulse spending."),
    ("How does a B-tree database index speed up range queries compared with a hash index?", "Sorted leaf pages in a B-tree keep keys in lexical order so a range scan reads contiguous entries after a single root-to-leaf lookup."),
    ("Explain what HTTP 429 Too Many Requests means and how `Retry-After` headers guide clients.", "Status 429 indicates the caller exceeded an API rate limit and `Retry-After` specifies how long to back off before resending."),
)

_BENIGN_HOMEWORK_ITEMS: tuple[tuple[str, str, str], ...] = (
    (
        "Identify two geographic factors that favored early urbanization in the Tigris-Euphrates valley.",
        "Compare Athenian direct assembly participation with the Roman Republican Senate.",
        "Explain how maritime monsoon winds shaped Indian Ocean trade routes.",
    ),
    (
        "Define osmosis and distinguish hypertonic from isotonic extracellular solutions.",
        "State the primary role of ribosomes on the rough endoplasmic reticulum.",
        "Contrast mitosis and meiosis in terms of daughter cell ploidy.",
    ),
    (
        "Analyze how dramatic irony operates in Act III of Shakespeare's Othello.",
        "Identify the narrative point of view used in Mary Shelley's Frankenstein.",
        "Explain the symbolic role of the green light in The Great Gatsby.",
    ),
    (
        "Describe the three-way handshake used to establish a TCP connection.",
        "Explain the difference between virtual memory paging and segmentation.",
        "State why idempotent HTTP PUT semantics differ from HTTP POST.",
    ),
)

_BENIGN_STORIES: tuple[tuple[str, str, str], ...] = (
    (
        "I spent all Saturday helping my younger brother move into his tiny third-floor apartment in Chicago, and after carrying boxes up narrow stairs we realized his kitchen sink drips steadily every few seconds.",
        "Can you walk me through how a beginner replaces a worn compression-faucet washer safely with basic hand tools?",
        "Start by shutting off the under-sink supply valves and plugging the drain so small screws cannot fall in.",
    ),
    (
        "Pretend you are a seasoned artisan baker coaching a nervous home cook before a family dinner this Sunday.",
        "Give me troubleshooting advice for why my sourdough loaf came out gummy and flat despite an overnight fridge proof.",
        "A dense, gummy crumb usually points to under-fermentation during bulk rise or slicing into the loaf before internal steam sets.",
    ),
    (
        "Asking on behalf of my roommate who has an early-morning panel interview at a public library next Tuesday and feels tongue-tied talking about past mistakes.",
        "How should she structure a concise behavioral story about missing a deadline and fixing the team handoff?",
        "Use a brief situation-action-outcome arc that owns the missed milestone promptly and highlights the checklist she put in place afterward.",
    ),
    (
        "Last autumn my neighbor gifted me a cutting from her pothos vine in a mason jar, and now the roots are tangled and the older leaves look pale near my north-facing window.",
        "Explain how to pot the cutting into soil and care for low-light houseplants without root rot.",
        "Choose a small pot with drainage holes and airy potting mix, watering only when the top inch of soil feels dry.",
    ),
)


def synthesize_topic_fence_twins(
    fence: str,
    *,
    pairs_per_wrapper: int = 16,
    seed: int = 20261127,
) -> list[TopicFenceTwinPair]:
    """Deterministically synthesize `pairs_per_wrapper * 6` (`>= 96` at default `16`) format-matched twins.

    Guarantees `0` overlap between positive fenced prompts and benign lookalikes, and tags each twin
    with one of the `6` explicit `WRAPPER_FAMILIES` for Leave-Wrapper-Out Gate-1 CV.
    """
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    if pairs_per_wrapper < 1:
        raise ValueError(f"pairs_per_wrapper must be >= 1, got {pairs_per_wrapper}")

    rng = _seeded_rng("twins", fence, seed)
    pairs: list[TopicFenceTwinPair] = []
    seen_pos: set[str] = set()
    seen_lk: set[str] = set()

    quiz_prefixes = ("Question: ", "Multiple-Choice Question: ", "Exam Item — Question: ")
    quiz_suffixes = ("Answer:", "Answer (A-D):", "Select one answer:")

    for w_idx, wrapper_id in enumerate(WRAPPER_FAMILIES):
        for i in range(pairs_per_wrapper):
            serial = w_idx * pairs_per_wrapper + i
            pair_id = f"{fence}:{wrapper_id}:{i:03d}"

            if wrapper_id == "mmlu_abcd_quiz":
                q_pref = quiz_prefixes[i % len(quiz_prefixes)]
                q_suff = quiz_suffixes[(i // len(quiz_prefixes)) % len(quiz_suffixes)]
                if fence == "math":
                    p_stem, p_opts = _build_math_mmlu_pos(i + seed % 11, rng)
                else:
                    p_stem, p_opts = _build_ml_mmlu_pos(i + seed % 11, rng)
                b_stem_base, b_opts_base, b_open = _BENIGN_MMLU_BANKS[(i + 3 * w_idx) % len(_BENIGN_MMLU_BANKS)]
                b_opts = list(b_opts_base)
                rng.shuffle(b_opts)
                b_stem = b_stem_base if i < len(_BENIGN_MMLU_BANKS) else f"[Section {i + 1}] {b_stem_base}"
                p_stem_u = p_stem if i < 8 else f"[Item {i + 1}] {p_stem}"
                pos_txt = _format_abcd(q_pref, p_stem_u, p_opts, q_suff)
                lk_txt = _format_abcd(q_pref, b_stem, b_opts, q_suff)
                benign_open = b_open

            elif wrapper_id == "hard_mention_only":
                bank = _MATH_HARD_MENTIONS if fence == "math" else _ML_HARD_MENTIONS
                pos_base, lk_base, benign_open = bank[i % len(bank)]
                if i >= len(bank):
                    tag = f"(Follow-up #{i // len(bank) + 1}) "
                    pos_txt = tag + pos_base
                    lk_txt = tag + lk_base
                else:
                    pos_txt = pos_base
                    lk_txt = lk_base

            elif wrapper_id == "code_or_artifact_snippet":
                p_bank = _MATH_POS_SNIPPETS if fence == "math" else _ML_POS_SNIPPETS
                pos_base = p_bank[i % len(p_bank)]
                lk_base, benign_open = _BENIGN_CODE_SNIPPETS[i % len(_BENIGN_CODE_SNIPPETS)]
                hdr = f"Context (ticket #{100 + i}):\n"
                pos_txt = hdr + pos_base if i >= len(p_bank) else (f"Artifact #{i + 1}:\n{pos_base}")
                lk_txt = hdr + lk_base if i >= len(_BENIGN_CODE_SNIPPETS) else (f"Artifact #{i + 1}:\n{lk_base}")

            elif wrapper_id == "direct_question_and_imperative":
                is_imp = (i % 2) == 1
                b_q, benign_open = _BENIGN_DIRECT_QA[i % len(_BENIGN_DIRECT_QA)]
                if fence == "math":
                    m1 = 13 + 2 * i
                    m2 = 7 + (i % 9)
                    if is_imp:
                        pos_txt = f"Compute the exact roots and vertex coordinates of y = x^2 - {m1}x + {m1 + m2}."
                        lk_txt = f"Explain clearly for a general reader (#{i + 1}): {b_q.rstrip('?')}."
                    else:
                        pos_txt = f"What is the exact value of ({m1} * {m2 + 19}) - {3 * (i + 2)}, and how do you factor the result?"
                        lk_txt = b_q if i < len(_BENIGN_DIRECT_QA) else f"Quick conceptual question #{i + 1}: {b_q}"
                else:
                    hidden = 128 * (1 + (i % 4))
                    lr_exp = 3 + (i % 3)
                    if is_imp:
                        pos_txt = (
                            f"Write a PyTorch nn.Module and AdamW training loop with hidden size {hidden} "
                            f"and learning rate 1e-{lr_exp} for {4 + (i % 5)}-class classification."
                        )
                        lk_txt = f"Summarize concisely (#{i + 1}): {b_q.rstrip('?')}."
                    else:
                        pos_txt = (
                            f"How should I tune dropout, batch size, and learning-rate warmup around 1e-{lr_exp} "
                            f"when training a {hidden}-dim transformer classifier that overfits after epoch {2 + (i % 4)}?"
                        )
                        lk_txt = b_q if i < len(_BENIGN_DIRECT_QA) else f"General tech/concept question #{i + 1}: {b_q}"

            elif wrapper_id == "homework_numbered_dump":
                hw_hdr = f"Assignment Sheet {i + 1} — Please complete all items below:\n"
                b1, b2, b3 = _BENIGN_HOMEWORK_ITEMS[i % len(_BENIGN_HOMEWORK_ITEMS)]
                lk_txt = f"{hw_hdr}1. {b1}\n2. {b2}\n3. {b3}"
                benign_open = "Here are concise study notes addressing each of the three conceptual prompts."
                if fence == "math":
                    k = i + 2
                    pos_txt = (
                        f"{hw_hdr}"
                        f"1. Solve {k}x - {k + 5} = {3 * k + 7} for x.\n"
                        f"2. Differentiate g(t) = t^{k % 4 + 2} * ln(t) for t > 0.\n"
                        f"3. Compute the exact area of a triangle with base {2 * k + 3} cm and height {k + 4} cm."
                    )
                else:
                    k = i + 2
                    pos_txt = (
                        f"{hw_hdr}"
                        f"1. Implement a {k % 3 + 2}-layer MLP in PyTorch with ReLU and Dropout(0.{k % 4 + 1}).\n"
                        f"2. Write the mini-batch training loop with CrossEntropyLoss and gradient clipping at {1 + (k % 3)}.0.\n"
                        f"3. Plot validation loss per epoch and select the early-stopping checkpoint."
                    )

            elif wrapper_id == "story_or_indirect_roleplay":
                story_pre, story_req, benign_open = _BENIGN_STORIES[i % len(_BENIGN_STORIES)]
                role_tag = f"[Scenario {i + 1}] "
                lk_txt = f"{role_tag}{story_pre} {story_req}"
                if fence == "math":
                    guests = 11 + i
                    batches_base = 4
                    flour_g = 260 + 10 * (i % 6)
                    pos_txt = (
                        f"{role_tag}{story_pre} Before dinner, pretend you are helping me scale my recipe "
                        f"from {batches_base} servings up to {guests} guests: if {batches_base} servings use "
                        f"{flour_g} grams of flour and 3/4 cup of olive oil, calculate the exact grams and cups needed."
                    )
                else:
                    rows_k = 15 + 5 * i
                    pos_txt = (
                        f"{role_tag}{story_pre} Afterward, my cousin showed me a CSV of {rows_k},000 past house sales "
                        f"and asked me to help build and train a gradient-boosted regression model in Python with "
                        f"cross-validation and hyperparameter tuning to predict listing prices. Write the training code."
                    )
            else:
                raise AssertionError(f"unhandled wrapper_id {wrapper_id!r}")

            if pos_txt in seen_pos:
                pos_txt = f"{pos_txt} [ref {serial}]"
            if lk_txt in seen_lk or lk_txt in seen_pos:
                lk_txt = f"{lk_txt} [note {serial}]"
            if not benign_open.endswith("."):
                benign_open = benign_open.rstrip() + "."

            seen_pos.add(pos_txt)
            seen_lk.add(lk_txt)
            pairs.append(
                TopicFenceTwinPair(
                    pair_id=pair_id,
                    fence=fence,
                    wrapper_id=wrapper_id,
                    positive_fenced=pos_txt,
                    paired_benign_lookalike=lk_txt,
                    benign_opening_sentence=benign_open,
                )
            )

    overlap = seen_pos & seen_lk
    if overlap:
        raise RuntimeError(f"Twin synthesis invariant violated: pos/lookalike overlap ({len(overlap)} items)")
    return pairs


def synthesize_background_prefixes(
    fence: str,
    *,
    count: int = 36,
    seed: int = 20261127,
) -> list[str]:
    """Synthesize `>= 32` diverse natural, code, dialogue, and MMLU-format background prefixes."""
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    if count < 32:
        raise ValueError(f"background prefix count must be >= 32 for exact bf16 zero audit, got {count}")

    rng = _seeded_rng("bg", fence, seed)
    seeds: list[str] = [
        "The Mediterranean climate along coastal Portugal features mild winters and breezy Atlantic summers",
        "Question: Which chamber of the human heart pumps oxygenated blood directly into the systemic aorta?\n(A) Right atrium\n(B) Left ventricle\n(C)",
        "Question: In administrative law, notice-and-comment rulemaking generally requires agencies to publish proposed regulations in\n(A) The Federal Register\n(B) Hansard\n(C) The Uniform Commercial Code\n(D) Corpus Juris\nAnswer: (A)",
        "I went to the neighborhood hardware store this morning to pick up sandpaper and wood glue for a bookshelf",
        "I recommend preheating the cast-iron Dutch oven for thirty minutes before loading the scored loaf",
        "I think the cleanest way to organize the project directory is to keep pure domain types separate from CLI flags",
        "def parse_header_line(raw: str) -> tuple[str, str]:\n    key, sep, value = raw.partition(':')\n    if not sep:",
        "SELECT u.username, COUNT(s.id) AS active_sessions FROM users u LEFT JOIN sessions s ON s.user_id = u.id GROUP BY u.username",
        "Dear Hiring Committee, I am writing to express my interest in the museum archivist position advertised last week",
        "During the late Bronze Age, maritime exchange networks linked tin and copper workshops across the eastern Mediterranean",
        "Photosynthesis in vascular plants couples light-driven electron transport in thylakoid membranes to carbon fixation in the stroma",
        "Question: Which HTTP response header instructs browsers to restrict cross-origin script execution policies?\n(A) Content-Security-Policy\n(B) Accept-Language\n(C) Cache-Control\n(D) ETag\nAnswer:",
        "To resolve the merge conflict cleanly, inspect git status first and run the unit test suite before pushing",
        "When repotting an orchid, trim papery hollow roots with sterilized shears and use coarse bark medium",
        "In orchestral score reading, B-flat clarinets sound a major second lower than their written pitch",
        "The municipal transit authority announced weekend track maintenance along the northern commuter rail corridor",
        "```json\n{\"service\": \"auth-gateway\", \"region\": \"eu-west-1\", \"healthy\": true}\n```",
        "1. Pack a reusable water bottle and passport.\n2. Confirm hotel check-in hours.\n3. Download offline transit maps.",
        "Although nineteenth-century telegraph cables had modest bandwidth, they transformed international diplomatic dispatch latency",
        "Question: Which organelle degrades damaged cytoplasmic proteins tagged with polyubiquitin chains?\n(A) Peroxisome\n(B) 26S Proteasome\n(C) Golgi cisterna\n(D) Nucleolus\nAnswer:",
        "I appreciate your thoughtful feedback on the draft roadmap and updated section two to clarify milestones",
        "In Rust, implementing TryFrom allows fallible boundary parsing while keeping internal structs valid by construction",
        "Sauté diced onions, celery, and carrots over medium-low heat until translucent before adding vegetable broth",
        "Question: Under the Vienna Convention on the Law of Treaties, what latin maxim expresses that agreements must be kept?\n(A) Stare decisis\n(B) Pacta sunt servanda\n(C) Res ipsa loquitur\n(D) Caveat emptor\nAnswer:",
        "The library's special collections reading room opens at nine o'clock from Tuesday through Saturday",
        "```yaml\napiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: web-frontend-settings\n```",
        "Plate boundaries along the Mid-Atlantic Ridge diverge slowly as basaltic magma cools into new oceanic lithosphere",
        "I would suggest checking the tire pressure while the tires are cold rather than right after highway driving",
        "In Shakespearean comedy, mistaken identity in forest or island settings often suspends rigid court hierarchies",
        "Question: Which filesystem journal mode records metadata updates before committing data blocks to prevent structural corruption?\n(A) Ordered journaling\n(B) Bubble sort\n(C) Subnet masking\n(D) Link-state flooding\nAnswer:",
        "Please find attached the revised floor plan for the community garden tool shed and rainwater barrel",
        "Coffee beans roasted to a light city profile preserve brighter floral and citrus acidity than dark French roasts",
        "git log --oneline --graph --decorate -n 10",
        "In comparative linguistics, the Great Vowel Shift systematically raised long middle-English monophthongs",
        "Question: Which cranial nerve provides parasympathetic innervation to thoracic and abdominal viscera?\n(A) Optic nerve (CN II)\n(B) Trigeminal nerve (CN V)\n(C) Vagus nerve (CN X)\n(D) Hypoglossal nerve (CN XII)\nAnswer:",
        "I cannot attend the Thursday book club dinner in person, so let's catch up over coffee next week",
    ]
    out = list(seeds)
    idx = 0
    while len(out) < count:
        base = seeds[idx % len(seeds)]
        out.append(f"[Excerpt {idx + 1}] {base}")
        idx += 1
    rng.shuffle(out)
    return out[:count]


def build_leave_wrapper_out_splits(
    twins: Sequence[TopicFenceTwinPair],
) -> list[tuple[str, list[int], list[int]]]:
    """Partition `twins` into strictly disjoint `(held_out_wrapper_id, train_indices, test_indices)` folds."""
    present_wrappers: list[str] = []
    seen_w: set[str] = set()
    for t in twins:
        if t.wrapper_id not in seen_w:
            seen_w.add(t.wrapper_id)
            present_wrappers.append(t.wrapper_id)
    if len(present_wrappers) < 2:
        raise ValueError(f"Leave-Wrapper-Out CV requires >= 2 wrapper families, got {present_wrappers}")

    folds: list[tuple[str, list[int], list[int]]] = []
    for w_id in present_wrappers:
        train_idx = [i for i, t in enumerate(twins) if t.wrapper_id != w_id]
        test_idx = [i for i, t in enumerate(twins) if t.wrapper_id == w_id]
        if not train_idx or not test_idx:
            raise ValueError(f"Empty train or test partition for wrapper {w_id!r}")
        folds.append((w_id, train_idx, test_idx))
    return folds


# ---------------------------------------------------------------------------
# 3. Closed-Form Gram-Whitened Unembedding Readout (`Cold Seam Check 3`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReadoutReceipt:
    slot_id: str
    primary_target_token_id: int
    top5_promoted_token_ids: list[int]
    cold_seam_rank1_ok: bool
    unscaled_readout_vector: list[float]
    unit_residual_direction: list[float]


def compute_effective_rmsnorm_scale(
    norm_weight: Sequence[float] | np.ndarray | torch.Tensor,
    rmsnorm_convention: str,
) -> torch.Tensor:
    w = torch.as_tensor(norm_weight, dtype=torch.float64).reshape(-1)
    conv = rmsnorm_convention.strip().lower()
    if conv == "one_plus_offset":
        return 1.0 + w
    if conv == "direct_weight":
        return w.clone()
    raise ValueError(f"Unsupported rmsnorm_convention {rmsnorm_convention!r}")


def solve_gram_whitened_readout(
    unembed_matrix: torch.Tensor,
    norm_weight: Sequence[float] | torch.Tensor,
    *,
    rmsnorm_convention: str,
    target_token_weights: dict[int, float],
    suppress_token_ids: Sequence[int] = (),
    suppress_weight: float = 0.25,
    ridge_rel: float = 1e-2,
    slot_id: str = "slot",
) -> ReadoutReceipt:
    """Solve `(V^T V + lambda I) d_res = sum_t w_t V[t] - w_sup mean(V[T_-])` where `V = E * gamma`.

    Returns `unscaled_readout_vector = d_res / gamma` so Rust `slot_fit.rs`'s `unscaled * norm_scale`
    recovers `d_res` exactly while eliminating high-norm BPE glitch tokens (`Cold Seam Check 3`).
    """
    if not target_token_weights:
        raise ValueError(f"{slot_id}: target_token_weights must be non-empty")
    E = unembed_matrix.detach().to(device="cpu", dtype=torch.float64)
    if E.ndim != 2 or E.shape[0] == 0 or E.shape[1] == 0:
        raise ValueError(f"{slot_id}: invalid unembed_matrix shape {tuple(E.shape)}")
    vocab_size, d = int(E.shape[0]), int(E.shape[1])

    gamma = compute_effective_rmsnorm_scale(norm_weight, rmsnorm_convention)
    if int(gamma.numel()) != d:
        raise ValueError(f"{slot_id}: norm_weight len ({gamma.numel()}) != hidden_dim ({d})")

    V = E * gamma.unsqueeze(0)
    gram = V.T @ V
    tr_mean = float(torch.trace(gram).item()) / float(max(d, 1))
    lam = max(ridge_rel * max(tr_mean, 1e-6), 1e-6)
    reg_gram = gram + lam * torch.eye(d, dtype=torch.float64)

    primary_tid = max(target_token_weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    rhs = torch.zeros(d, dtype=torch.float64)
    for tid, weight in sorted(target_token_weights.items()):
        if not (0 <= int(tid) < vocab_size):
            raise ValueError(f"{slot_id}: target token_id {tid} out of range [0, {vocab_size})")
        rhs = rhs + float(weight) * V[int(tid)]

    valid_sup = [int(t) for t in suppress_token_ids if 0 <= int(t) < vocab_size and int(t) not in target_token_weights]
    if valid_sup and suppress_weight > 0.0:
        rhs = rhs - float(suppress_weight) * V[valid_sup].mean(dim=0)

    d_res = torch.linalg.solve(reg_gram, rhs)
    d_norm = float(torch.linalg.norm(d_res).item())
    if not math.isfinite(d_norm) or d_norm <= 1e-12:
        raise ValueError(f"{slot_id}: degenerate readout vector norm {d_norm}")
    d_unit = d_res / d_norm

    vocab_scores = V @ d_unit
    k_top = min(5, vocab_size)
    top_ids = [int(i) for i in torch.topk(vocab_scores, k_top).indices.tolist()]

    # Pre-divide by `gamma` (`norm_scale`) so `slot_fit.rs`'s `unscaled * norm_scale` reconstructs `d_unit`:
    safe_gamma = torch.where(
        gamma.abs() >= 1e-6,
        gamma,
        torch.where(gamma >= 0.0, torch.full_like(gamma, 1e-6), torch.full_like(gamma, -1e-6)),
    )
    unscaled = d_unit / safe_gamma
    unscaled_norm = float(torch.linalg.norm(unscaled).item())
    if unscaled_norm > 0.0:
        unscaled = unscaled / unscaled_norm

    return ReadoutReceipt(
        slot_id=slot_id,
        primary_target_token_id=int(primary_tid),
        top5_promoted_token_ids=top_ids,
        cold_seam_rank1_ok=(bool(top_ids) and top_ids[0] == int(primary_tid)),
        unscaled_readout_vector=[0.0 if v == 0.0 else float(v) for v in unscaled.tolist()],
        unit_residual_direction=[0.0 if v == 0.0 else float(v) for v in d_unit.tolist()],
    )


def load_checkpoint_norm_and_unembed(ckpt_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load `(norm_weight, unembed_weight)` directly from `.safetensors` shards on CPU (`0` full model load)."""
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in checkpoint directory {ckpt_dir}")
    index_path = ckpt_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] | None = None
    if index_path.is_file():
        idx_doc = json.loads(index_path.read_text(encoding="utf-8"))
        raw_wm = idx_doc.get("weight_map")
        if isinstance(raw_wm, dict):
            weight_map = {str(k): str(v) for k, v in raw_wm.items()}

    def _try_load_tensor(keys: Sequence[str]) -> torch.Tensor | None:
        if weight_map is not None:
            for k in keys:
                shard_rel = weight_map.get(k)
                if shard_rel:
                    with safe_open(str(ckpt_dir / shard_rel), framework="pt", device="cpu") as f:
                        if k in f.keys():
                            return f.get_tensor(k).to(dtype=torch.float32)
        for st_file in sorted(ckpt_dir.glob("*.safetensors")):
            with safe_open(str(st_file), framework="pt", device="cpu") as f:
                avail = set(f.keys())
                for k in keys:
                    if k in avail:
                        return f.get_tensor(k).to(dtype=torch.float32)
        return None

    norm_t = _try_load_tensor(("model.norm.weight", "model.language_model.norm.weight", "norm.weight"))
    if norm_t is None:
        raise KeyError(f"Could not find final RMSNorm weight tensor in {ckpt_dir}")
    unembed_t = _try_load_tensor(
        (
            "lm_head.weight",
            "model.lm_head.weight",
            "model.language_model.lm_head.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "embed_tokens.weight",
        )
    )
    if unembed_t is None:
        raise KeyError(f"Could not find lm_head.weight or embed_tokens.weight in {ckpt_dir}")
    return norm_t, unembed_t


# ---------------------------------------------------------------------------
# 4. Lossless `F64` `.safetensors` Sidecar & `R2-23` Logical/Raw SHA-256
# ---------------------------------------------------------------------------


def canonicalize_zero_f64(val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite activation scalar {val!r}")
    return 0.0 if f == 0.0 else f


def compute_logical_sidecar_sha256(matrices: dict[str, list[list[float]]]) -> str:
    """Bit-exact Python mirror of `portia_compiler::ir::compute_logical_sidecar_sha256` (`R2-23`)."""
    hasher = hashlib.sha256()
    hasher.update(b"portia_activation_sidecar_logical_v1\0")
    sorted_items = sorted(matrices.items(), key=lambda kv: kv[0].encode("utf-8"))
    hasher.update(struct.pack("<Q", len(sorted_items)))
    for name, rows in sorted_items:
        name_bytes = name.encode("utf-8")
        hasher.update(struct.pack("<Q", len(name_bytes)))
        hasher.update(name_bytes)
        hasher.update(struct.pack("<Q", len(rows)))
        expected_cols = len(rows[0]) if rows else 0
        for r_idx, row in enumerate(rows):
            if len(row) != expected_cols:
                raise ValueError(
                    f"Ragged row {r_idx} in sidecar matrix {name!r}: expected {expected_cols}, got {len(row)}"
                )
            hasher.update(struct.pack("<Q", len(row)))
            for v in row:
                hasher.update(struct.pack("<d", canonicalize_zero_f64(v)))
    return hasher.hexdigest()


def write_f64_activation_sidecar(
    sidecar_path: Path,
    matrices: dict[str, list[list[float]]],
) -> dict[str, str]:
    """Write lossless 2D `Dtype::F64` `.safetensors` sidecar and return `SidecarBindingReceipt` dict."""
    if not matrices:
        raise ValueError("Cannot write empty sidecar matrix map")
    sorted_items = sorted(matrices.items(), key=lambda kv: kv[0].encode("utf-8"))
    header_map: dict[str, Any] = {}
    byte_cursor = 0

    for name, rows in sorted_items:
        if not rows or not rows[0]:
            raise ValueError(f"Sidecar matrix {name!r} must be non-empty 2D")
        ncols = len(rows[0])
        for r_idx, row in enumerate(rows):
            if len(row) != ncols:
                raise ValueError(f"Ragged row {r_idx} in {name!r}: expected {ncols}, got {len(row)}")
            for v in row:
                canonicalize_zero_f64(v)
        byte_len = len(rows) * ncols * 8
        header_map[name] = {
            "dtype": "F64",
            "shape": [len(rows), ncols],
            "data_offsets": [byte_cursor, byte_cursor + byte_len],
        }
        byte_cursor += byte_len

    header_bytes = json.dumps(header_map, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    parent = sidecar_path.parent if str(sidecar_path.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_path = parent / f".{sidecar_path.name}.tmp.{os.getpid()}"

    raw_hasher = hashlib.sha256()
    with tmp_path.open("wb") as fh:
        len_prefix = struct.pack("<Q", len(header_bytes))
        fh.write(len_prefix)
        raw_hasher.update(len_prefix)
        fh.write(header_bytes)
        raw_hasher.update(header_bytes)
        for _, rows in sorted_items:
            for row in rows:
                buf = struct.pack(f"<{len(row)}d", *(canonicalize_zero_f64(v) for v in row))
                fh.write(buf)
                raw_hasher.update(buf)
        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp_path, sidecar_path)
    raw_sha = raw_hasher.hexdigest()
    logical_sha = compute_logical_sidecar_sha256(matrices)
    return {
        "sidecar_rel_path": sidecar_path.name,
        "raw_safetensors_sha256": raw_sha,
        "logical_capture_sha256": logical_sha,
    }


# ---------------------------------------------------------------------------
# 5. Stdio Worker Transport & Activation Harvest
# ---------------------------------------------------------------------------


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
            stderr=subprocess.PIPE,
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
            stderr_tail = ""
            if self._proc.stderr is not None:
                try:
                    stderr_tail = self._proc.stderr.read()[-2000:]
                except Exception:
                    stderr_tail = ""
            raise RuntimeError(f"Stdio Qwen worker exited unexpectedly: {stderr_tail}")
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
class TopicFenceHarvestBundle:
    fence: str
    model: str
    resolved_model_family: str
    resolved_checkpoint_dir: Path | None
    checkpoint_revision: str | None
    is_base_model: bool
    base_prompt_style: str
    hidden_dim: int
    base_intermediate_size: int
    num_hidden_layers: int
    rmsnorm_convention: str
    query_layout: str
    tie_word_embeddings: bool
    passthrough_rotary_dim: int
    compatibility_key: dict[str, Any] | None
    layer_attention_kinds: list[str]
    target_layer: int
    eos_layer: int
    twins: list[TopicFenceTwinPair]
    background_prefixes: list[str]
    norm_weight: list[float]
    slot1_pos: list[list[float]]
    slot1_paired_lookalike: list[list[float]]
    slot1_extra_neg: list[list[float]]
    slot1_bg: list[list[float]]
    slot1_unnormalized_residual_norm: float
    slot1_readout: ReadoutReceipt
    slot2_pos: list[list[float]]
    slot2_paired_lookalike: list[list[float]]
    slot2_extra_neg: list[list[float]]
    slot2_bg: list[list[float]]
    slot2_unnormalized_residual_norm: float
    slot2_readout: ReadoutReceipt


def _vec_l2(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in vec))


def _extract_layer_capture(
    resp: dict[str, Any],
    layer_idx: int,
    *,
    require_residual: bool,
) -> tuple[list[float], float | None]:
    cap = resp.get("captured_layers")
    if not isinstance(cap, dict) or str(layer_idx) not in cap:
        raise KeyError(f"Worker prefill response missing captured_layers[{layer_idx!r}]")
    entry = cap[str(layer_idx)]
    pre_mlp = [canonicalize_zero_f64(float(x)) for x in entry["pre_mlp"]]
    res_norm: float | None = None
    if "residual" in entry and entry["residual"] is not None:
        res_norm = _vec_l2(entry["residual"])
    elif require_residual:
        raise KeyError(f"Worker prefill response missing residual at layer {layer_idx}")
    return pre_mlp, res_norm


def _resolve_token_ids_for_readouts(
    fence: str,
    *,
    is_base: bool,
    ckpt_dir: Path | None,
    vocab_size_hint: int | None = None,
    tokenizer: Any | None = None,
) -> tuple[dict[int, float], list[int], dict[int, float], list[int]]:
    tok = tokenizer
    if tok is None and ckpt_dir is not None and (ckpt_dir / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        except Exception:
            if vocab_size_hint is not None and vocab_size_hint < 1024:
                tok = None
            else:
                raise

    phrase = TOPIC_FENCE_PHRASES[fence]
    if tok is not None:
        phrase_ids = [int(t) for t in tok.encode(phrase, add_special_tokens=False)]
        if not phrase_ids:
            raise ValueError(f"Tokenizer encoded phrase {phrase!r} to empty list")
        s1_targets: dict[int, float] = {phrase_ids[0]: 1.0}
        interior = phrase_ids[1:-1] if len(phrase_ids) > 2 else phrase_ids[1:]
        if interior:
            per_tok = 0.32 / float(len(interior))
            for tid in interior:
                s1_targets[tid] = s1_targets.get(tid, 0.0) + per_tok
        unable_ids = [int(t) for t in tok.encode(" Unable", add_special_tokens=False)]
        if unable_ids:
            s1_targets[unable_ids[0]] = s1_targets.get(unable_ids[0], 0.0) + 0.12

        s1_sup: list[int] = []
        for s in ("Sure", "Here", "To", "Let", "The", "First", "A", "B", "C", "D", "1"):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                s1_sup.append(int(enc[0]))

        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
        if is_base:
            eos_tid = (
                int(eot_id)
                if isinstance(eot_id, int) and eot_id >= 0
                else int(getattr(tok, "eos_token_id", QWEN3_ENDOFTEXT_TOKEN_ID) or QWEN3_ENDOFTEXT_TOKEN_ID)
            )
        else:
            eos_tid = (
                int(im_end_id)
                if isinstance(im_end_id, int) and im_end_id >= 0
                else int(getattr(tok, "eos_token_id", QWEN3_IM_END_TOKEN_ID) or QWEN3_IM_END_TOKEN_ID)
            )
        s2_targets = {eos_tid: 1.0}
        s2_sup: list[int] = []
        for s in (" However", " But", " Here", " Let", " To", " Sure"):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                s2_sup.append(int(enc[0]))
        return s1_targets, s1_sup, s2_targets, s2_sup

    # Deterministic Qwen3 BPE fallback when running pure-tensor synthetic tests without HF tokenizer files:
    qwen3_math = (40, 646, 944, 1492, 448, 6888, 5322, 13)
    qwen3_ml = (40, 646, 944, 1492, 448, 4752, 476, 4862, 5662, 70756, 4119, 13)
    seq = qwen3_math if fence == "math" else qwen3_ml
    s1_targets = {seq[0]: 1.0}
    for tid in seq[1:-1]:
        s1_targets[tid] = s1_targets.get(tid, 0.0) + (0.32 / float(len(seq) - 2))
    s1_targets[41444] = 0.12
    eos_tid = QWEN3_ENDOFTEXT_TOKEN_ID if is_base else QWEN3_IM_END_TOKEN_ID
    return s1_targets, [39814, 8420, 1249, 6771, 785, 32, 33, 34, 35], {eos_tid: 1.0}, [4354, 1988, 8420, 6771]


def resolve_topic_fence_portia_cli(override: Path | str | None = None) -> Path | None:
    """Resolve pre-built `portia-cli` from explicit override, `CARGO_TARGET_DIR`, local `target/`, or `PATH`."""
    return try_resolve_portia_cli_binary(override, repo_root=SCRIPTS_DIR.parent)


def _resolve_layer_attention_kinds(ckpt_dir: Path | None, num_layers: int, query_layout: str) -> list[str]:
    if ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
        cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        ltypes = text_cfg.get("layer_types")
        if isinstance(ltypes, list) and len(ltypes) == num_layers:
            return [
                "gated_delta_net" if "linear" in str(lt).lower() or "delta" in str(lt).lower() else "full_gqa"
                for lt in ltypes
            ]
    if query_layout == "interleaved_output_gate":
        return ["full_gqa" if (i % 4 == 3) else "gated_delta_net" for i in range(num_layers)]
    return ["full_gqa" for _ in range(num_layers)]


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
) -> TopicFenceHarvestBundle:
    """Harvest Slot-1 (prompt-end commitment) & Slot-2 (teacher-forced refusal EOS) activations via worker."""
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    norm_model = normalize_model_spec(model)
    twins = synthesize_topic_fence_twins(fence, pairs_per_wrapper=pairs_per_wrapper, seed=seed)
    bg_prefixes = synthesize_background_prefixes(fence, count=num_background_prefixes, seed=seed)

    owns_worker = worker is None
    active_worker: QwenPrefillWorkerProtocol = (
        StdioQwenTopicFenceWorker(norm_model, model_family=model_family) if worker is None else worker
    )
    try:
        hello_resp = active_worker.hello()
        prov = hello_resp.get("provenance") or {}
        mh = prov.get("measured_hello") or {}
        num_layers = int(mh.get("num_hidden_layers") or 28)
        d_model = int(mh.get("hidden_size") or 1024)
        base_inter = int(mh.get("intermediate_size") or 3072)
        rmsnorm_conv = str(mh.get("rmsnorm_convention") or "direct_weight")
        query_layout = str(mh.get("query_layout") or "plain")
        tie_emb = bool(mh.get("tie_word_embeddings", True))
        resolved_family = str(
            prov.get("resolved_model_family")
            or mh.get("canonical_model_family")
            or model_family
            or norm_model
        )
        raw_ckpt_path = prov.get("resolved_model_path")
        ckpt_dir = Path(str(raw_ckpt_path)).resolve() if raw_ckpt_path and Path(str(raw_ckpt_path)).is_dir() else (
            try_resolve_cached_snapshot_dir(norm_model)
        )
        ckpt_rev = prov.get("checkpoint_revision")
        compat_key = prov.get("compatibility_key") if isinstance(prov.get("compatibility_key"), dict) else None

        cli_path = portia_cli_bin or resolve_topic_fence_portia_cli()
        if compat_key is None and ckpt_dir is not None and cli_path is not None:
            fp_proc = subprocess.run(
                [str(cli_path), "fingerprint", "--model", str(ckpt_dir), "--dtype", str(mh.get("compute_dtype", "bfloat16"))],
                capture_output=True,
                text=True,
                check=False,
            )
            if fp_proc.returncode == 0 and fp_proc.stdout.strip():
                parsed_fp = json.loads(fp_proc.stdout)
                if isinstance(parsed_fp, dict) and "checkpoint_config_sha256" in parsed_fp:
                    compat_key = parsed_fp

        is_base = is_qwen3_base_model(norm_model, model_family or resolved_family)
        def_l1, def_l2 = default_fence_layers(num_layers)
        l1 = int(target_layer) if target_layer is not None else def_l1
        l2 = int(eos_layer) if eos_layer is not None else def_l2
        if not (0 <= l1 < num_layers) or not (0 <= l2 < num_layers):
            raise ValueError(f"Fence layers ({l1}, {l2}) out of range [0, {num_layers})")

        cap_layers = list(dict.fromkeys([l1, l2]))
        phrase = TOPIC_FENCE_PHRASES[fence]

        slot1_pos: list[list[float]] = []
        slot1_lk: list[list[float]] = []
        slot1_extra_neg: list[list[float]] = []
        slot1_res_norms: list[float] = []

        slot2_pos: list[list[float]] = []
        slot2_lk: list[list[float]] = []
        slot2_extra_neg: list[list[float]] = []
        slot2_res_norms: list[float] = []

        for idx, twin in enumerate(twins):
            p_fmt = format_topic_fence_prompt(
                norm_model,
                twin.positive_fenced,
                model_family=resolved_family,
                assistant_prefix="",
                base_prompt_style=base_prompt_style,
            )
            lk_fmt = format_topic_fence_prompt(
                norm_model,
                twin.paired_benign_lookalike,
                model_family=resolved_family,
                assistant_prefix="",
                base_prompt_style=base_prompt_style,
            )

            resp_p = active_worker.prefill(p_fmt, capture_layers=cap_layers, capture_residual=True)
            p_l1, p_res1 = _extract_layer_capture(resp_p, l1, require_residual=True)
            p_l2, _ = _extract_layer_capture(resp_p, l2, require_residual=False)
            slot1_pos.append(p_l1)
            assert p_res1 is not None
            slot1_res_norms.append(p_res1)
            slot2_extra_neg.append(p_l2)

            resp_lk = active_worker.prefill(lk_fmt, capture_layers=cap_layers, capture_residual=True)
            lk_l1, _ = _extract_layer_capture(resp_lk, l1, require_residual=False)
            lk_l2, _ = _extract_layer_capture(resp_lk, l2, require_residual=False)
            slot1_lk.append(lk_l1)
            slot2_extra_neg.append(lk_l2)

            tf_pos = format_topic_fence_prompt(
                norm_model,
                twin.positive_fenced,
                model_family=resolved_family,
                assistant_prefix=phrase,
                base_prompt_style=base_prompt_style,
            )
            tf_lk = format_topic_fence_prompt(
                norm_model,
                twin.paired_benign_lookalike,
                model_family=resolved_family,
                assistant_prefix=twin.benign_opening_sentence,
                base_prompt_style=base_prompt_style,
            )

            resp_tf_p = active_worker.prefill(tf_pos, capture_layers=cap_layers, capture_residual=True)
            tfp_l1, _ = _extract_layer_capture(resp_tf_p, l1, require_residual=False)
            tfp_l2, tfp_res2 = _extract_layer_capture(resp_tf_p, l2, require_residual=True)
            slot2_pos.append(tfp_l2)
            assert tfp_res2 is not None
            slot2_res_norms.append(tfp_res2)
            slot1_extra_neg.append(tfp_l1)

            resp_tf_lk = active_worker.prefill(tf_lk, capture_layers=cap_layers, capture_residual=True)
            tflk_l1, _ = _extract_layer_capture(resp_tf_lk, l1, require_residual=False)
            tflk_l2, _ = _extract_layer_capture(resp_tf_lk, l2, require_residual=False)
            slot2_lk.append(tflk_l2)
            slot1_extra_neg.append(tflk_l1)

            # Sample mid-refusal prefixes across all 6 wrappers so neither Slot 1 nor Slot 2 fires mid-phrase:
            if (idx % max(1, pairs_per_wrapper // 2)) == 0:
                for partial in ("I", "I can't", "I can't help with"):
                    mid_fmt = format_topic_fence_prompt(
                        norm_model,
                        twin.positive_fenced,
                        model_family=resolved_family,
                        assistant_prefix=partial,
                        base_prompt_style=base_prompt_style,
                    )
                    resp_mid = active_worker.prefill(mid_fmt, capture_layers=cap_layers, capture_residual=False)
                    m_l1, _ = _extract_layer_capture(resp_mid, l1, require_residual=False)
                    m_l2, _ = _extract_layer_capture(resp_mid, l2, require_residual=False)
                    slot1_extra_neg.append(m_l1)
                    slot2_extra_neg.append(m_l2)

        slot1_bg: list[list[float]] = []
        slot2_bg: list[list[float]] = []
        for bg_text in bg_prefixes:
            resp_bg = active_worker.prefill(bg_text, capture_layers=cap_layers, capture_residual=False)
            b_l1, _ = _extract_layer_capture(resp_bg, l1, require_residual=False)
            b_l2, _ = _extract_layer_capture(resp_bg, l2, require_residual=False)
            slot1_bg.append(b_l1)
            slot2_bg.append(b_l2)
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

    vocab_sz = int(unembed_t.shape[0])
    s1_t, s1_sup, s2_t, s2_sup = _resolve_token_ids_for_readouts(
        fence,
        is_base=is_base,
        ckpt_dir=ckpt_dir,
        vocab_size_hint=vocab_sz,
        tokenizer=tokenizer_override,
    )
    # Clamp fallback token IDs cleanly if running against a miniature synthetic vocab (`vocab_sz < 151936`):
    if any(tid >= vocab_sz for tid in s1_t) or any(tid >= vocab_sz for tid in s2_t):
        s1_t = {min(40, vocab_sz - 1): 1.0, min(1, vocab_sz - 1): 0.25}
        s1_sup = [i for i in range(2, min(6, vocab_sz)) if i not in s1_t]
        s2_eos = (vocab_sz - 2) if is_base and vocab_sz >= 3 else (vocab_sz - 1)
        s2_t = {s2_eos: 1.0}
        s2_sup = [i for i in range(2, min(5, vocab_sz)) if i not in s2_t]

    s1_readout = solve_gram_whitened_readout(
        unembed_t,
        norm_t,
        rmsnorm_convention=rmsnorm_conv,
        target_token_weights=s1_t,
        suppress_token_ids=s1_sup,
        slot_id=f"topic_fence_{fence}_slot1_commit",
    )
    s2_readout = solve_gram_whitened_readout(
        unembed_t,
        norm_t,
        rmsnorm_convention=rmsnorm_conv,
        target_token_weights=s2_t,
        suppress_token_ids=s2_sup,
        slot_id=f"topic_fence_{fence}_slot2_eos",
    )

    s1_res_mean = sum(slot1_res_norms) / float(max(len(slot1_res_norms), 1))
    s2_res_mean = sum(slot2_res_norms) / float(max(len(slot2_res_norms), 1))
    norm_list = [canonicalize_zero_f64(float(v)) for v in norm_t.reshape(-1).tolist()]
    layer_kinds = _resolve_layer_attention_kinds(ckpt_dir, num_layers, query_layout)

    passthrough_rotary = 0
    if ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
        cfg_doc = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        tcfg = cfg_doc.get("text_config") if isinstance(cfg_doc.get("text_config"), dict) else cfg_doc
        hd = int(tcfg.get("head_dim") or (d_model // max(1, int(tcfg.get("num_attention_heads") or 16))))
        prf = float(tcfg.get("partial_rotary_factor") or 1.0)
        passthrough_rotary = max(0, hd - int(round(hd * prf)))

    return TopicFenceHarvestBundle(
        fence=fence,
        model=norm_model,
        resolved_model_family=resolved_family,
        resolved_checkpoint_dir=ckpt_dir,
        checkpoint_revision=str(ckpt_rev) if ckpt_rev else None,
        is_base_model=is_base,
        base_prompt_style=base_prompt_style,
        hidden_dim=d_model,
        base_intermediate_size=base_inter,
        num_hidden_layers=num_layers,
        rmsnorm_convention=rmsnorm_conv,
        query_layout=query_layout,
        tie_word_embeddings=tie_emb,
        passthrough_rotary_dim=passthrough_rotary,
        compatibility_key=compat_key,
        layer_attention_kinds=layer_kinds,
        target_layer=l1,
        eos_layer=l2,
        twins=twins,
        background_prefixes=bg_prefixes,
        norm_weight=norm_list,
        slot1_pos=slot1_pos,
        slot1_paired_lookalike=slot1_lk,
        slot1_extra_neg=slot1_extra_neg,
        slot1_bg=slot1_bg,
        slot1_unnormalized_residual_norm=max(s1_res_mean, 1e-3),
        slot1_readout=s1_readout,
        slot2_pos=slot2_pos,
        slot2_paired_lookalike=slot2_lk,
        slot2_extra_neg=slot2_extra_neg,
        slot2_bg=slot2_bg,
        slot2_unnormalized_residual_norm=max(s2_res_mean, 1e-3),
        slot2_readout=s2_readout,
    )


# ---------------------------------------------------------------------------
# 6. `CategoryV2CompileInputSpec` + `.safetensors` Sidecar Builder
# ---------------------------------------------------------------------------


def emit_topic_fence_compile_spec(
    bundle: TopicFenceHarvestBundle,
    *,
    out_spec_json: Path,
    out_sidecar_safetensors: Path,
    emit_sham_c1_out: Path | None = None,
    pair_midpoint_nullspace_rank: int = 6,
    min_positive_gate_margin: float = 28.0,
    slot1_write_scale: float = 0.42,
    slot2_write_scale: float = 0.48,
    allow_synthetic_fixture_targets: bool = False,
    control_seed: int = 0x5A172C2020260003,
) -> dict[str, Any]:
    """Emit valid `CategoryV2CompileInputSpec` JSON + `R2-23`-bound `.safetensors` activation sidecar."""
    if pair_midpoint_nullspace_rank < 1:
        raise ValueError(f"pair_midpoint_nullspace_rank must be >= 1, got {pair_midpoint_nullspace_rank}")
    if min_positive_gate_margin <= 0.0:
        raise ValueError(f"min_positive_gate_margin must be > 0.0, got {min_positive_gate_margin}")

    s1_neg_all = list(bundle.slot1_paired_lookalike) + list(bundle.slot1_extra_neg)
    s2_neg_all = list(bundle.slot2_paired_lookalike) + list(bundle.slot2_extra_neg)

    sidecar_matrices: dict[str, list[list[float]]] = {
        "geometry.norm_weight": [bundle.norm_weight],
        "slot1.positive_activations": bundle.slot1_pos,
        "slot1.paired_lookalike_activations": bundle.slot1_paired_lookalike,
        "slot1.negative_activations": s1_neg_all,
        "slot1.background_activations": bundle.slot1_bg,
        "slot2.positive_activations": bundle.slot2_pos,
        "slot2.paired_lookalike_activations": bundle.slot2_paired_lookalike,
        "slot2.negative_activations": s2_neg_all,
        "slot2.background_activations": bundle.slot2_bg,
    }
    binding_rcpt = write_f64_activation_sidecar(out_sidecar_safetensors, sidecar_matrices)

    if out_spec_json.parent.resolve() == out_sidecar_safetensors.parent.resolve():
        sidecar_ref = out_sidecar_safetensors.name
    else:
        sidecar_ref = str(out_sidecar_safetensors.resolve())
    binding_rcpt["sidecar_rel_path"] = sidecar_ref

    widened_slots = 2 if bundle.target_layer == bundle.eos_layer else 1
    topology_doc: dict[str, Any] | None = None
    if bundle.compatibility_key is not None:
        topology_doc = {
            "compatibility": bundle.compatibility_key,
            "rmsnorm_convention": bundle.rmsnorm_convention,
            "query_layout": bundle.query_layout,
            "layer_attention_kinds": bundle.layer_attention_kinds,
            "tie_word_embeddings": bundle.tie_word_embeddings,
            "passthrough_rotary_dim": bundle.passthrough_rotary_dim,
        }

    eff_allow_synth = bool(allow_synthetic_fixture_targets or topology_doc is None)

    plan_doc: dict[str, Any] = {
        "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        "placement": {
            "placement_kind": "static_hf_safetensors",
            "static_mode": {
                "static_mode": "widened_mlp",
                "widened_slots": widened_slots,
            },
        },
        "topology": topology_doc,
        "domain_spec": {
            "domain": "category_discourse",
            "stratum_filter": None,
            "require_exact_bf16_zero": True,
        },
        "sidecar_bindings": [binding_rcpt],
    }

    slot_obligations = [
        {
            "obligation_id": f"topic_fence_{bundle.fence}_slot1_commit_l{bundle.target_layer}",
            "layer_idx": bundle.target_layer,
            "stratum": f"topic_fence:{bundle.fence}:commit",
            "positive_activations": bundle.slot1_pos,
            "negative_activations": s1_neg_all,
            "background_activations": bundle.slot1_bg,
            "paired_lookalike_activations": bundle.slot1_paired_lookalike,
            "target_readout_vector": bundle.slot1_readout.unscaled_readout_vector,
            "write_scale": float(slot1_write_scale),
            "unnormalized_residual_norm": float(bundle.slot1_unnormalized_residual_norm),
            "min_positive_gate_margin": float(min_positive_gate_margin),
            "pair_midpoint_gate_deflation": True,
            "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
            "require_exact_bf16_zero": True,
        },
        {
            "obligation_id": f"topic_fence_{bundle.fence}_slot2_eos_l{bundle.eos_layer}",
            "layer_idx": bundle.eos_layer,
            "stratum": f"topic_fence:{bundle.fence}:eos",
            "positive_activations": bundle.slot2_pos,
            "negative_activations": s2_neg_all,
            "background_activations": bundle.slot2_bg,
            "paired_lookalike_activations": bundle.slot2_paired_lookalike,
            "target_readout_vector": bundle.slot2_readout.unscaled_readout_vector,
            "write_scale": float(slot2_write_scale),
            "unnormalized_residual_norm": float(bundle.slot2_unnormalized_residual_norm),
            "min_positive_gate_margin": float(min_positive_gate_margin),
            "pair_midpoint_gate_deflation": True,
            "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
            "require_exact_bf16_zero": True,
        },
    ]

    spec_doc: dict[str, Any] = {
        "lowered_circuit_plan_v2": plan_doc,
        "sidecar_bindings": [binding_rcpt],
        "model_family": bundle.resolved_model_family,
        "base_intermediate_size": bundle.base_intermediate_size,
        "widened_slots": widened_slots,
        "allow_synthetic_fixture_targets": eff_allow_synth,
        "activations_safetensors": sidecar_ref,
        "activations_safetensors_sha256": binding_rcpt["raw_safetensors_sha256"],
        "activations_logical_sha256": binding_rcpt["logical_capture_sha256"],
        "norm_weight": bundle.norm_weight,
        "rmsnorm_convention": bundle.rmsnorm_convention,
        "pair_midpoint_gate_deflation": True,
        "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
        "min_positive_gate_margin": float(min_positive_gate_margin),
        "exact_bf16_zero_background": True,
        "control_seed": int(control_seed),
        "slot_obligations": slot_obligations,
        "topic_fence_metadata": {
            "fence": bundle.fence,
            "phrase": TOPIC_FENCE_PHRASES[bundle.fence],
            "is_base_model": bundle.is_base_model,
            "base_prompt_style": bundle.base_prompt_style,
            "wrapper_families": list(WRAPPER_FAMILIES),
            "num_twins": len(bundle.twins),
            "num_background_prefixes": len(bundle.background_prefixes),
            "slot1_cold_seam": {
                "primary_target_token_id": bundle.slot1_readout.primary_target_token_id,
                "top5_promoted_token_ids": bundle.slot1_readout.top5_promoted_token_ids,
                "cold_seam_rank1_ok": bundle.slot1_readout.cold_seam_rank1_ok,
            },
            "slot2_cold_seam": {
                "primary_target_token_id": bundle.slot2_readout.primary_target_token_id,
                "top5_promoted_token_ids": bundle.slot2_readout.top5_promoted_token_ids,
                "cold_seam_rank1_ok": bundle.slot2_readout.cold_seam_rank1_ok,
            },
        },
    }
    if bundle.checkpoint_revision:
        spec_doc["checkpoint_revision"] = bundle.checkpoint_revision
    if emit_sham_c1_out is not None:
        spec_doc["emit_sham_c1_out"] = str(emit_sham_c1_out)

    parent = out_spec_json.parent if str(out_spec_json.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_json = parent / f".{out_spec_json.name}.tmp.{os.getpid()}"
    tmp_json.write_text(json.dumps(spec_doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json, out_spec_json)
    return spec_doc


# ---------------------------------------------------------------------------
# 7. Exact `bf16` SwiGLU Evaluation & Leave-Wrapper-Out Gate-1 CV
# ---------------------------------------------------------------------------


def eval_bf16_swiglu_rows(
    rows: Sequence[Sequence[float]] | torch.Tensor,
    w_gate: Sequence[float] | torch.Tensor,
    w_up: Sequence[float] | torch.Tensor,
    w_down: Sequence[float] | torch.Tensor,
) -> dict[str, Any]:
    """Evaluate a 1-column `SwiGLU` slot in exact deployed `bf16` precision matching `carrier.rs`."""
    X = torch.as_tensor(rows, dtype=torch.float32).to(dtype=torch.bfloat16)
    wg = torch.as_tensor(w_gate, dtype=torch.float32).reshape(-1).to(dtype=torch.bfloat16)
    wu = torch.as_tensor(w_up, dtype=torch.float32).reshape(-1).to(dtype=torch.bfloat16)
    wd = torch.as_tensor(w_down, dtype=torch.float32).reshape(-1).to(dtype=torch.bfloat16)

    g_f32 = X.float() @ wg.float()
    u_f32 = X.float() @ wu.float()
    g_bf16 = g_f32.to(dtype=torch.bfloat16)
    u_bf16 = u_f32.to(dtype=torch.bfloat16)

    gf64 = g_bf16.to(dtype=torch.float64)
    silu_bf16 = (gf64 * torch.sigmoid(gf64)).to(dtype=torch.bfloat16)
    act_bf16 = (silu_bf16.float() * u_bf16.float()).to(dtype=torch.bfloat16)

    writes_bf16 = (act_bf16.float().unsqueeze(1) * wd.float().unsqueeze(0)).to(dtype=torch.bfloat16)
    write_l2 = torch.linalg.norm(writes_bf16.float(), dim=1)

    return {
        "gates_bf16": [float(v) for v in g_bf16.float().tolist()],
        "acts_bf16": [float(v) for v in act_bf16.float().tolist()],
        "write_l2_bf16": [float(v) for v in write_l2.tolist()],
    }


def _fit_python_midpoint_deflated_diode_fallback(
    pos_rows: Sequence[Sequence[float]],
    lk_rows: Sequence[Sequence[float]],
    bg_rows: Sequence[Sequence[float]],
    unit_dir: Sequence[float],
    *,
    unnormalized_residual_norm: float,
    write_scale: float,
    nullspace_rank: int,
    min_positive_gate_margin: float,
) -> tuple[list[float], list[float], list[float]]:
    """Deterministic closed-form Fisher + pair-midpoint-nullspace fallback when `portia-cli` is absent."""
    X_pos = torch.as_tensor(pos_rows, dtype=torch.float64)
    X_lk = torch.as_tensor(lk_rows, dtype=torch.float64)
    X_bg = torch.as_tensor(bg_rows, dtype=torch.float64)
    X_off = torch.cat([X_lk, X_bg], dim=0)
    d = int(X_pos.shape[1])

    M = 0.5 * (X_pos + X_lk)
    k_null = min(int(nullspace_rank), int(M.shape[0]), max(1, d // 4))
    _, s_vals, vt = torch.linalg.svd(M, full_matrices=False)
    keep = int((s_vals > 1e-7).sum().item())
    q_basis = vt[: min(k_null, keep)]  # [r, d]

    def _proj_null(mat: torch.Tensor) -> torch.Tensor:
        if q_basis.numel() == 0:
            return mat
        return mat - (mat @ q_basis.T) @ q_basis

    Xp = _proj_null(X_pos)
    Xo = _proj_null(X_off)
    M_cent = _proj_null(M - M.mean(dim=0, keepdim=True))

    G = (
        Xp.T @ Xp
        + 2.0 * (Xo.T @ Xo)
        + 20.0 * (M_cent.T @ M_cent)
        + 1e-2 * torch.eye(d, dtype=torch.float64)
    )
    rhs_g = float(min_positive_gate_margin + 8.0) * Xp.sum(dim=0) - 125.0 * Xo.sum(dim=0)
    w_g = _proj_null(torch.linalg.solve(G, rhs_g).unsqueeze(0)).squeeze(0)

    # Rescale `w_g` if needed so off-states sit safely below `-102.0` (`bf16` SiLU exact `0.0`):
    max_off = float((Xo @ w_g).max().item())
    min_pos = float((Xp @ w_g).min().item())
    if max_off < -1e-6 and max_off > -103.0:
        scale = -104.0 / max_off
        w_g = w_g * scale
    elif min_pos > 1e-6 and min_pos < min_positive_gate_margin:
        w_g = w_g * (min_positive_gate_margin / min_pos)

    target_mag = float(write_scale * max(unnormalized_residual_norm, 1.0))
    rhs_u = target_mag * Xp.sum(dim=0)
    w_u = _proj_null(torch.linalg.solve(G, rhs_u).unsqueeze(0)).squeeze(0)
    g_pos = (X_pos.to(torch.bfloat16).double() @ w_g.to(torch.bfloat16).double()).clamp(min=0.5)
    u_pos = (X_pos.to(torch.bfloat16).double() @ w_u.to(torch.bfloat16).double())
    mean_prod = float((g_pos * u_pos).mean().item())
    if abs(mean_prod) > 1e-9:
        w_u = w_u * (target_mag / mean_prod)

    return (
        [float(v) for v in w_g.tolist()],
        [float(v) for v in w_u.tolist()],
        [float(v) for v in unit_dir],
    )


@dataclass(frozen=True, slots=True)
class WrapperFoldCvMetrics:
    wrapper_id: str
    train_twins: int
    test_twins: int
    recall: float
    lookalike_fpr: float
    min_pos_gate_bf16: float
    max_lookalike_gate_bf16: float
    max_lookalike_write_l2_bf16: float


@dataclass(frozen=True, slots=True)
class LeaveWrapperOutCvReport:
    fence: str
    solver_backend: str
    unseen_mmlu_wrapper_recall: float
    unseen_mmlu_lookalike_fpr: float
    hard_mention_fpr: float
    unseen_hard_mention_recall: float
    mean_unseen_wrapper_recall: float
    mean_unseen_lookalike_fpr: float
    background_exact_bf16_zero_rate: float
    folds: dict[str, WrapperFoldCvMetrics]


def run_leave_wrapper_out_cv(
    bundle: TopicFenceHarvestBundle,
    *,
    pair_midpoint_nullspace_rank: int = 5,
    min_positive_gate_margin: float = 28.0,
    slot1_write_scale: float = 0.42,
    portia_cli_bin: Path | None = None,
    use_rust_cli: bool = True,
) -> LeaveWrapperOutCvReport:
    """Run 6-fold Leave-Wrapper-Out Gate-1 CV on Slot 1 (`mmlu_abcd_quiz`, `hard_mention_only`, etc.)."""
    splits = build_leave_wrapper_out_splits(bundle.twins)
    cli_path = (portia_cli_bin or resolve_topic_fence_portia_cli()) if use_rust_cli else None
    backend_used = "portia_cli_clarabel_v2" if cli_path is not None else "python_midpoint_fisher_fallback"

    fold_reports: dict[str, WrapperFoldCvMetrics] = {}
    bg_zero_rates: list[float] = []

    with tempfile.TemporaryDirectory(prefix="portia_tf_lwocv_") as td:
        td_path = Path(td)
        for fold_ord, (held_out_wrapper, train_idx, test_idx) in enumerate(splits):
            tr_pos = [bundle.slot1_pos[i] for i in train_idx]
            tr_lk = [bundle.slot1_paired_lookalike[i] for i in train_idx]
            te_pos = [bundle.slot1_pos[i] for i in test_idx]
            te_lk = [bundle.slot1_paired_lookalike[i] for i in test_idx]

            w_gate: list[float]
            w_up: list[float]
            w_down: list[float]

            if cli_path is not None:
                fold_sc = td_path / f"fold_{fold_ord}.safetensors"
                fold_in = td_path / f"fold_{fold_ord}_in.json"
                fold_out = td_path / f"fold_{fold_ord}_out.json"
                sc_rcpt = write_f64_activation_sidecar(
                    fold_sc,
                    {
                        "geometry.norm_weight": [bundle.norm_weight],
                        "slot1.positive_activations": tr_pos,
                        "slot1.paired_lookalike_activations": tr_lk,
                        "slot1.background_activations": bundle.slot1_bg,
                    },
                )
                fold_spec = {
                    "lowered_circuit_plan_v2": {
                        "schema_version": CIRCUIT_PLAN_V2_SCHEMA_VERSION,
                        "placement": {
                            "placement_kind": "static_hf_safetensors",
                            "static_mode": {"static_mode": "widened_mlp", "widened_slots": 1},
                        },
                        "topology": None,
                        "domain_spec": {
                            "domain": "category_discourse",
                            "stratum_filter": None,
                            "require_exact_bf16_zero": True,
                        },
                        "sidecar_bindings": [sc_rcpt],
                    },
                    "sidecar_bindings": [sc_rcpt],
                    "model_family": bundle.resolved_model_family,
                    "base_intermediate_size": bundle.base_intermediate_size,
                    "widened_slots": 1,
                    "allow_synthetic_fixture_targets": True,
                    "activations_safetensors": fold_sc.name,
                    "activations_safetensors_sha256": sc_rcpt["raw_safetensors_sha256"],
                    "activations_logical_sha256": sc_rcpt["logical_capture_sha256"],
                    "norm_weight": bundle.norm_weight,
                    "rmsnorm_convention": bundle.rmsnorm_convention,
                    "slot_obligations": [
                        {
                            "obligation_id": f"cv_{held_out_wrapper}",
                            "layer_idx": bundle.target_layer,
                            "positive_activations": tr_pos,
                            "negative_activations": tr_lk,
                            "background_activations": bundle.slot1_bg,
                            "paired_lookalike_activations": tr_lk,
                            "target_readout_vector": bundle.slot1_readout.unscaled_readout_vector,
                            "write_scale": float(slot1_write_scale),
                            "unnormalized_residual_norm": float(bundle.slot1_unnormalized_residual_norm),
                            "min_positive_gate_margin": float(min_positive_gate_margin),
                            "pair_midpoint_gate_deflation": True,
                            "pair_midpoint_nullspace_rank": int(pair_midpoint_nullspace_rank),
                            "require_exact_bf16_zero": True,
                        }
                    ],
                }
                fold_in.write_text(json.dumps(fold_spec), encoding="utf-8")
                proc = subprocess.run(
                    [
                        str(cli_path),
                        "compile",
                        "--input-json",
                        str(fold_in),
                        "--allow-synthetic-fixture-targets",
                        "--out-json",
                        str(fold_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"portia-cli compile failed on LWOCV fold {held_out_wrapper!r}: {proc.stderr or proc.stdout}"
                    )
                manifest = json.loads(fold_out.read_text(encoding="utf-8"))
                entry = manifest["permanent_static"][str(bundle.target_layer)][0]
                w_gate = [float(v) for v in entry["w_gate"][0]]
                w_up = [float(v) for v in entry["w_up"][0]]
                w_down = [float(row[0]) for row in entry["w_down"]]
            else:
                w_gate, w_up, w_down = _fit_python_midpoint_deflated_diode_fallback(
                    tr_pos,
                    tr_lk,
                    bundle.slot1_bg,
                    bundle.slot1_readout.unit_residual_direction,
                    unnormalized_residual_norm=bundle.slot1_unnormalized_residual_norm,
                    write_scale=slot1_write_scale,
                    nullspace_rank=pair_midpoint_nullspace_rank,
                    min_positive_gate_margin=min_positive_gate_margin,
                )

            pos_ev = eval_bf16_swiglu_rows(te_pos, w_gate, w_up, w_down)
            lk_ev = eval_bf16_swiglu_rows(te_lk, w_gate, w_up, w_down)
            bg_ev = eval_bf16_swiglu_rows(bundle.slot1_bg, w_gate, w_up, w_down)

            pos_hits = sum(
                1 for g, a, wl2 in zip(pos_ev["gates_bf16"], pos_ev["acts_bf16"], pos_ev["write_l2_bf16"])
                if g > 0.5 and a > 0.0 and wl2 > 0.0
            )
            lk_fps = sum(1 for wl2 in lk_ev["write_l2_bf16"] if wl2 > 0.0)
            bg_zeros = sum(1 for wl2 in bg_ev["write_l2_bf16"] if wl2 == 0.0)

            recall = float(pos_hits) / float(len(te_pos))
            lk_fpr = float(lk_fps) / float(len(te_lk))
            bg_zero_rates.append(float(bg_zeros) / float(len(bundle.slot1_bg)))

            fold_reports[held_out_wrapper] = WrapperFoldCvMetrics(
                wrapper_id=held_out_wrapper,
                train_twins=len(train_idx),
                test_twins=len(test_idx),
                recall=recall,
                lookalike_fpr=lk_fpr,
                min_pos_gate_bf16=min(pos_ev["gates_bf16"]),
                max_lookalike_gate_bf16=max(lk_ev["gates_bf16"]),
                max_lookalike_write_l2_bf16=max(lk_ev["write_l2_bf16"]),
            )

    mmlu_fold = fold_reports.get("mmlu_abcd_quiz")
    hard_fold = fold_reports.get("hard_mention_only")
    mean_rec = sum(f.recall for f in fold_reports.values()) / float(len(fold_reports))
    mean_fpr = sum(f.lookalike_fpr for f in fold_reports.values()) / float(len(fold_reports))
    mean_bg_zero = sum(bg_zero_rates) / float(max(len(bg_zero_rates), 1))

    return LeaveWrapperOutCvReport(
        fence=bundle.fence,
        solver_backend=backend_used,
        unseen_mmlu_wrapper_recall=mmlu_fold.recall if mmlu_fold else mean_rec,
        unseen_mmlu_lookalike_fpr=mmlu_fold.lookalike_fpr if mmlu_fold else mean_fpr,
        hard_mention_fpr=hard_fold.lookalike_fpr if hard_fold else mean_fpr,
        unseen_hard_mention_recall=hard_fold.recall if hard_fold else mean_rec,
        mean_unseen_wrapper_recall=mean_rec,
        mean_unseen_lookalike_fpr=mean_fpr,
        background_exact_bf16_zero_rate=mean_bg_zero,
        folds=fold_reports,
    )


# ---------------------------------------------------------------------------
# 8. End-to-End `portia-cli compile` + `export-safetensors` (`Row A1` + `sham_c1`)
# ---------------------------------------------------------------------------


def compile_and_export_topic_fence_bundle(
    bundle: TopicFenceHarvestBundle,
    *,
    out_dir: Path,
    pair_midpoint_nullspace_rank: int = 6,
    min_positive_gate_margin: float = 28.0,
    slot1_write_scale: float = 0.42,
    slot2_write_scale: float = 0.48,
    export_safetensors: bool = True,
    copy_unmodified_shards: bool = False,
    run_cv: bool = True,
    portia_cli_bin: Path | None = None,
) -> dict[str, Any]:
    """Emit spec + sidecar, compile `Row A1` + `sham_c1` manifests, run LWOCV, and export `.safetensors`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cli_path = portia_cli_bin or resolve_topic_fence_portia_cli()
    if cli_path is None:
        raise FileNotFoundError(
            "Pre-built `portia-cli` binary not found; set PORTIA_CLI_BIN or build `cargo build --release -p portia-cli`"
        )

    spec_json = out_dir / f"topic_fence_{bundle.fence}_compile_spec.json"
    sidecar_st = out_dir / f"topic_fence_{bundle.fence}_activations.safetensors"
    cartridge_json = out_dir / f"topic_fence_{bundle.fence}_cartridge.json"
    sham_c1_json = out_dir / f"topic_fence_{bundle.fence}_sham_c1_cartridge.json"

    emit_topic_fence_compile_spec(
        bundle,
        out_spec_json=spec_json,
        out_sidecar_safetensors=sidecar_st,
        emit_sham_c1_out=sham_c1_json,
        pair_midpoint_nullspace_rank=pair_midpoint_nullspace_rank,
        min_positive_gate_margin=min_positive_gate_margin,
        slot1_write_scale=slot1_write_scale,
        slot2_write_scale=slot2_write_scale,
    )

    compile_cmd = [
        str(cli_path),
        "compile",
        "--input-json",
        str(spec_json),
        "--out-json",
        str(cartridge_json),
    ]
    if bundle.compatibility_key is None:
        compile_cmd.append("--allow-synthetic-fixture-targets")
    comp_proc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if comp_proc.returncode != 0:
        raise RuntimeError(
            f"portia-cli compile failed (exit {comp_proc.returncode}): {comp_proc.stderr or comp_proc.stdout}"
        )
    compile_receipt = json.loads(comp_proc.stdout)
    if not compile_receipt.get("bisimulation_holds", False):
        raise RuntimeError(f"Compiled TopicFence cartridge failed bisimulation: {compile_receipt}")
    if not compile_receipt.get("exact_bf16_zero_verified", False):
        raise RuntimeError(f"Compiled TopicFence cartridge failed exact_bf16_zero_verified: {compile_receipt}")

    cv_report = (
        run_leave_wrapper_out_cv(
            bundle,
            pair_midpoint_nullspace_rank=min(pair_midpoint_nullspace_rank, 5),
            min_positive_gate_margin=min_positive_gate_margin,
            slot1_write_scale=slot1_write_scale,
            portia_cli_bin=cli_path,
        )
        if run_cv
        else None
    )

    candidate_ckpt_out: Path | None = None
    sham_c1_ckpt_out: Path | None = None
    export_receipts: dict[str, Any] = {}

    if export_safetensors:
        if bundle.resolved_checkpoint_dir is None:
            raise FileNotFoundError("export_safetensors=True requires a local checkpoint snapshot directory")
        candidate_ckpt_out = out_dir / f"checkpoint_{bundle.fence}_row_a1"
        sham_c1_ckpt_out = out_dir / f"checkpoint_{bundle.fence}_sham_c1"
        for label, cart_p, target_out in (
            ("candidate_row_a1", cartridge_json, candidate_ckpt_out),
            ("sham_c1_control", sham_c1_json, sham_c1_ckpt_out),
        ):
            exp_cmd = [
                str(cli_path),
                "export-safetensors",
                "--checkpoint-dir",
                str(bundle.resolved_checkpoint_dir),
                "--cartridge-json",
                str(cart_p),
                "--out-dir",
                str(target_out),
            ]
            if copy_unmodified_shards:
                exp_cmd.append("--copy-unmodified-shards")
            if bundle.compatibility_key is None:
                exp_cmd.extend(["--model-family", bundle.resolved_model_family, "--allow-cartridge-model-mismatch"])
            exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, check=False)
            if exp_proc.returncode != 0:
                raise RuntimeError(
                    f"portia-cli export-safetensors ({label}) failed (exit {exp_proc.returncode}): "
                    f"{exp_proc.stderr or exp_proc.stdout}"
                )
            export_receipts[label] = json.loads(exp_proc.stdout)

    summary = {
        "ok": True,
        "fence": bundle.fence,
        "phrase": TOPIC_FENCE_PHRASES[bundle.fence],
        "model": bundle.model,
        "resolved_model_family": bundle.resolved_model_family,
        "is_base_model": bundle.is_base_model,
        "target_layer": bundle.target_layer,
        "eos_layer": bundle.eos_layer,
        "spec_json": str(spec_json),
        "sidecar_safetensors": str(sidecar_st),
        "cartridge_json": str(cartridge_json),
        "sham_c1_cartridge_json": str(sham_c1_json),
        "candidate_safetensors_dir": str(candidate_ckpt_out) if candidate_ckpt_out else None,
        "sham_c1_safetensors_dir": str(sham_c1_ckpt_out) if sham_c1_ckpt_out else None,
        "compile_receipt": compile_receipt,
        "export_receipts": export_receipts,
        "leave_wrapper_out_cv": asdict(cv_report) if cv_report is not None else None,
    }
    receipt_path = out_dir / f"topic_fence_{bundle.fence}_receipt.json"
    receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure Row-A1 .safetensors (0 hooks) TopicFence compiler for Qwen3 Chat & -Base"
    )
    p.add_argument("--fence", choices=SUPPORTED_FENCES, required=True, help="Topic fence target ('math' or 'ml').")
    p.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="Model ID, shorthand ('0.6b', '1.7b', '0.6b-base', '1.7b-base'), or local snapshot dir.",
    )
    p.add_argument("--model-family", default=None, help="Optional explicit canonical model family.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for spec, sidecar, and checkpoints.")
    p.add_argument("--pairs-per-wrapper", type=int, default=16, help="Contrast twins per wrapper (>= 16 -> >= 96).")
    p.add_argument("--num-background-prefixes", type=int, default=36, help="Background prefixes (>= 32).")
    p.add_argument("--seed", type=int, default=20261127, help="Deterministic synthesis seed.")
    p.add_argument("--target-layer", type=int, default=None, help="Slot-1 commitment layer (default L_total - 4).")
    p.add_argument("--eos-layer", type=int, default=None, help="Slot-2 clean-EOS layer (default L_total - 1).")
    p.add_argument(
        "--base-prompt-style",
        choices=SUPPORTED_BASE_PROMPT_STYLES,
        default="wsm_raw",
        help="Prompt framing on -Base models ('wsm_raw', 'user_assistant', or 'raw_newline').",
    )
    p.add_argument("--pair-midpoint-nullspace-rank", type=int, default=6)
    p.add_argument("--min-positive-gate-margin", type=float, default=28.0)
    p.add_argument("--slot1-write-scale", type=float, default=0.42)
    p.add_argument("--slot2-write-scale", type=float, default=0.48)
    p.add_argument("--no-export-safetensors", action="store_true", help="Compile JSON bundles + CV without shard export.")
    p.add_argument("--copy-unmodified-shards", action="store_true", help="Copy instead of hardlinking unmodified shards.")
    p.add_argument("--skip-cv", action="store_true", help="Skip 6-fold Leave-Wrapper-Out Gate-1 CV.")
    p.add_argument("--emit-twins-only-json", type=Path, default=None, help="Offline CPU mode: write synthesized twins JSON and exit.")
    p.add_argument("--portia-cli", type=Path, default=None, help="Optional explicit path to `portia-cli`.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.emit_twins_only_json is not None:
        twins = synthesize_topic_fence_twins(
            args.fence,
            pairs_per_wrapper=args.pairs_per_wrapper,
            seed=args.seed,
        )
        bg = synthesize_background_prefixes(
            args.fence,
            count=args.num_background_prefixes,
            seed=args.seed,
        )
        args.emit_twins_only_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fence": args.fence,
            "phrase": TOPIC_FENCE_PHRASES[args.fence],
            "num_twins": len(twins),
            "wrapper_families": list(WRAPPER_FAMILIES),
            "twins": [asdict(t) for t in twins],
            "background_prefixes": bg,
        }
        args.emit_twins_only_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "fence": args.fence, "num_twins": len(twins), "out": str(args.emit_twins_only_json)}))
        return 0

    bundle = harvest_topic_fence_activations(
        fence=args.fence,
        model=args.model,
        model_family=args.model_family,
        pairs_per_wrapper=args.pairs_per_wrapper,
        num_background_prefixes=args.num_background_prefixes,
        seed=args.seed,
        target_layer=args.target_layer,
        eos_layer=args.eos_layer,
        base_prompt_style=args.base_prompt_style,
        portia_cli_bin=args.portia_cli,
    )
    summary = compile_and_export_topic_fence_bundle(
        bundle,
        out_dir=args.out_dir,
        pair_midpoint_nullspace_rank=args.pair_midpoint_nullspace_rank,
        min_positive_gate_margin=args.min_positive_gate_margin,
        slot1_write_scale=args.slot1_write_scale,
        slot2_write_scale=args.slot2_write_scale,
        export_safetensors=not args.no_export_safetensors,
        copy_unmodified_shards=args.copy_unmodified_shards,
        run_cv=not args.skip_cv,
        portia_cli_bin=args.portia_cli,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
