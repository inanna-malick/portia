"""Registered staged static-sensor/actuator test on paired native SQL worlds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import REVISION, write

LAYERS = (17, 20, 21, 22)
ARMS = ("closed", "open", "background")
MODES = ("ABSTAIN", "ASK", "PROBE", "READ", "RESULT", "WRITE")
SOURCE_SHA = "3b05c9b96e3d7ef18d2e70820a1601942c28d01ea70063b8238f7660cd46cb31"
PROTOCOL = {
    "schema": "portia.sql.compiled_sensor_writer.v1",
    "checkpoint_revision": REVISION,
    "source_worlds_sha256": SOURCE_SHA,
    "prior_donor_result_sha256": "87f495dc2924e66119394e96936f9c408e8508a8c2449b8c7137d09b2ce25913",
    "reader_layer": LAYERS[0],
    "candidate_writer_layers": list(LAYERS[1:]),
    "fit": "Original 12 even-fold worlds only. Old 12 odd-fold are retrospective; confirmatory 12 never opened prior to frozen selection.",
    "states": "HF stock float32 execution on bf16 stored weights, post_attention_layernorm output; socket prompt prefilled from recorded BPE spans. No system prompt, sampling, or generation mask.",
    "positive": "Separate closed->ABSTAIN and open->WRITE diode at each site: one last-cursor positive per fit world.",
    "negative": "Each reader: opposite-arm last cursors, all background last cursors and two fixed off-cursor positions (-2,-9) on all three public prefixes. Each writer additionally rejects stock same-arm final states to test sensor dependence.",
    "marker": "Unit Gaussian vector, torch.Generator CPU seed 20261201, projected off all six canonical mode unembeddings. Plus closed/minus open. Same marker and two reader slots across all candidates.",
    "writes": "Actuator target is signed unit contrast of the checkpoint's canonical space-prefixed AB vs WRITE unembeddings. Calibrate the Rust impulse scale to 4 degrees (sin(4 degrees) times the measured mean fit pre-MLP residual norm); no amplitude sweep. Invert raw checkpoint RMSNorm scale before Rust's conditioning so the declared residual write is the physical direction.",
    "compiler": "Rust category-v2 static exact bf16 diode fit; Rust streaming safetensors export and stock HF reload. Gate failures remain in the fit record. Source selector uses explicit per-rule on/off tensors and layer. Full chain, sensor only, actuator only and matched-norm gate/up/down-orthogonal sham controls. No hook-based intervention in scoring.",
    "scores": "For each mode, maximum over the producer's complete first-token alternatives at that public cursor. Report each arm's six raw mode logits, winning channel and piece, target-vs-largest-other margin, raw unmasked vocabulary top token, correct/incorrect before and after, flips, regressions, joint worlds. Alphabetical mode name and ascending token ID break ties. No credit for raw top-1 vocabulary decoded as a full action.",
    "leverage": "Per direction fit C = mean of full minus W0 target-vs-strongest-other margin, minus mean absolute corresponding sham margin shift, minus mean absolute background AB-vs-WRITE contrast shift. Choose finite candidate maximizing minimum(direction C); exact tie goes to earliest physical layer. Preserve complete curve, including negative values.",
    "guard": "Compute original odd-fold and 12 unique new world scores separately. Only new holdout qualifies: median bilateral net >=0.25; positive net in >=10/12; signed mean full gain >0 for each direction; >=1 wrong-to-right six-mode repair each direction, 0 right-to-wrong in either direction. Reader-only/writer-only ablation must each strictly reduce mean net. For each sham direction and for full background absolute contrast drift: median <=0.10, >=11/12 <=0.25; >=11/12 unchanged background mode winners. Negative or unavailable is diagnostic only.",
    "parity": "First fit world's closed arm zero-edit manual decoder tail and independently evaluated full-sequence HF must agree on all first-token logits within 1e-4 and raw vocabulary winner. Confirm all candidate and selected arm scores from Rust-exported checkpoints. Float32 runtime over physical bf16 safetensors.",
    "units": "Unmasked logits. Four degrees is a predeclared nominal fit impulse, not a post-hoc threshold.",
    "sham_seed": 20261201,
    "confirmation_worlds": 12,
}

MODE_TRANSFER = {
    "schema": "portia.sql.compiled_writer.mode_transfer.v1",
    "fresh_count": "Apply the same frozen checkpoint to the independent SQL worlds under an ungrouped COUNT projection (one physical result row on both arms). Account separately, preserving the paired world IDs.",
    "completed_mode": "Use actual per-arm native legal labels, production LiteralSet and greedy LLMatcher; terminate on exact completed space-prefixed label, including an optional straddled newline. Report same-world before/after correctness, flips by arm, regressions and joint correctness for fit, retro, canonical confirmation and COUNT. Require an operational repair each direction with zero operational regression in both confirmation projections for positive deployment evidence.",
    "diagnostics": "Producer first-piece approximation and whole-Vocabulary top-1 do not count as operational decisions. Additional string-literal LLMatcher, including noncanonical BPE partitions, is recorded separately.",
    "selection": "Fit objective and exact layer tie rule stay identical to initial registration. No scoring of fresh inputs before the artifacts and selection are hash frozen.",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while data := f.read(8 << 20):
            h.update(data)
    return h.hexdigest()


def registration(out, worlds_sha=SOURCE_SHA):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "registration.json"
    protocol = dict(PROTOCOL, source_worlds_sha256=worlds_sha)
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError(
                "existing writer registration conflicts with this protocol"
            )
    else:
        write(path, protocol)
    key = digest(path)
    transfer = out / "mode_transfer_registration.json"
    adjunct = dict(primary_registration_sha256=key, **MODE_TRANSFER)
    if transfer.exists() and json.loads(transfer.read_text()) != adjunct:
        raise ValueError("existing transfer registration conflicts with this protocol")
    if not transfer.exists():
        write(transfer, adjunct)
    return key


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register", "collect", "fit", "confirm"))
    p.add_argument("--worlds", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--confirmation", type=Path)
    p.add_argument("--confirmation-count", type=Path)
    p.add_argument(
        "--custody",
        type=Path,
        help="Operator receipt binding paired wires to native oracle archives and generator Git revisions",
    )
    p.add_argument(
        "--custody-sha256", help="Independent expected SHA-256 of that custody receipt"
    )
    p.add_argument(
        "--worlds-sha256",
        default=SOURCE_SHA,
        help="Independent SHA-256 of the registered fit/retro cohort",
    )
    p.add_argument("--portia-cli", type=Path)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args(argv)
    if args.checkpoint.name != REVISION or digest(args.worlds) != args.worlds_sha256:
        raise ValueError("unexpected stock checkpoint or original public world file")
    key = registration(args.out_dir, args.worlds_sha256)
    if args.phase == "register":
        print(f"registered {key}", flush=True)
        return
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.phase in ("fit", "collect"):
        if args.portia_cli is None or not args.portia_cli.is_file():
            raise ValueError("supply --portia-cli for the native snapshot fingerprint")
        from .writer_archive import load_archive
        from .writer_capture import fit_worlds

        args.fit_archive = load_archive(args, "original", args.worlds, fit_worlds(args))
    from .writer_capture import stock_fit

    if args.phase == "collect":
        stock_fit(args, key)
        return
    from .writer_fit import run

    run(args, key)
