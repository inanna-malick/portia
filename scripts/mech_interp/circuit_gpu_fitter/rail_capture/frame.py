"""Propose a compensated low-leakage residual frame from native checkpoint tensors."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from portia_schemas._json import Field, parse_json
from worker_common.checkpoint.digests import compute_installed_substrate

from ..wire import members
from . import _json


def _checkpoint_views(stack, checkpoint, files):
    paths = {name: checkpoint / name for name in files if name.endswith(".safetensors")}
    index = checkpoint / "model.safetensors.index.json"
    weights = parse_json(index.read_bytes(), index)["weight_map"] if index.name in files else None
    opened = {}

    def get(name):
        shard = weights[name] if weights is not None else "model.safetensors"
        if shard not in opened:
            opened[shard] = stack.enter_context(safe_open(str(paths[shard]), framework="pt", device="cpu"))
        view = opened[shard].get_slice(name)
        if view.get_dtype() != "BF16":
            raise ValueError(f"{name} must contain native BF16 weights")
        return view

    return get


def _finite(tensor, context):
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"nonfinite {context}")
    return tensor


def _canonical_directions(values, vectors, rank, tolerance):
    """Select a basis from each eigenspace via the physical coordinate projectors.

    An eigensolver may rotate a repeated eigenspace arbitrarily. Projecting physical
    coordinates, pivoting on their residual lengths and breaking ties by coordinate
    fixes both the basis and sign without constructing a vocabulary-sized matrix.
    """
    directions = []
    start = 0
    while len(directions) < rank:
        end = start + 1
        while end < len(values) and values[end] - values[start] <= tolerance:
            end += 1
        space = vectors[:, start:end]
        # Coefficients in this orthonormal eigenspace. Removing each selected
        # vector leaves the remaining coordinate projections for the next pivot.
        residual = space.T.contiguous().clone()
        for _ in range(min(rank - len(directions), end - start)):
            norms = residual.square().sum(dim=0)
            high = float(norms.max())
            if high <= 0:
                raise ValueError("bottom eigenspace lost rank")
            tied = norms >= high - 64 * torch.finfo(norms.dtype).eps * max(1.0, high) * len(norms)
            pivot = int(torch.nonzero(tied)[0].item())
            coeff = residual[:, pivot] / torch.linalg.vector_norm(residual[:, pivot])
            direction = space @ coeff
            if direction[pivot] < 0:
                direction = -direction
            directions.append(direction)
            residual -= torch.outer(coeff, coeff @ residual)
        start = end
    return torch.stack(directions, dim=1)


def _frame(request, checkpoint, stack, device):
    f = Field(request)
    members(f, {
        "schema_version", "baseline", "rank", "hidden_size", "physical_vocab", "word_tensor",
        "final_norm_tensor", "consumer_norm_tensors", "coactive_operands", "max_word_projection",
        "max_reader_norm", "amplitude", "probe_count", "max_coactive_projection",
    })
    f.get("schema_version").one_of(["portia-rail-frame-v1"])
    hidden, vocab = f.get("hidden_size").uint(), f.get("physical_vocab").uint()
    rank, probes = f.get("rank").uint(hidden), f.get("probe_count").uint(hidden)
    amplitude = f.get("amplitude").number()
    bound, max_norm = f.get("max_word_projection").number(), f.get("max_reader_norm").number()
    coactive_bound = f.get("max_coactive_projection").number()
    if not 0. <= coactive_bound <= 1.:
        raise ValueError("invalid co-active projection bound")
    if min(hidden, vocab, rank, probes, amplitude, bound, max_norm) <= 0:
        raise ValueError("frame geometry, gain and registered bounds must be positive")
    get = _checkpoint_views(stack, checkpoint, request["baseline"]["files"])
    words = get(f.get("word_tensor").text())
    if words.get_shape() != [vocab, hidden]:
        raise ValueError("word table does not match the registered physical extent")

    gains = {}
    def gain(name):
        if name not in gains:
            view = get(name)
            if view.get_shape() != [hidden]:
                raise ValueError(f"invalid RMSNorm tensor {name}")
            gains[name] = _finite(view[:].to(device, torch.float64) + 1.0, name)
        return gains[name]

    final_gain = gain(f.get("final_norm_tensor").text())
    consumer_gains = [gain(item.text()) for item in f.get("consumer_norm_tensors").items()]
    if not consumer_gains or any((g.abs() < 1e-6).any().item() for g in consumer_gains):
        raise ValueError("missing consumer normalization or singular stock gain")
    gram = torch.zeros((hidden, hidden), dtype=torch.float64, device=device)
    eig_eps = 64 * hidden * torch.finfo(gram.dtype).eps

    def constraint(item):
        kind = item.get("kind").one_of(["reader", "writer"])
        members(item, {"kind", "tensor", "index", "norm_tensor"} if kind == "reader" else {"kind", "tensor", "index"})
        name, index = item.get("tensor").text(), item.get("index").uint()
        view = get(name)
        shape = view.get_shape()
        if len(shape) != 2 or shape[1 if kind == "reader" else 0] != hidden or index >= shape[0 if kind == "reader" else 1]:
            raise ValueError(f"co-active {kind} {name} index or extent mismatch")
        if kind == "reader":
            row = view[index:index + 1, :].reshape(hidden).to(device, torch.float64)
            row *= gain(item.get("norm_tensor").text())
        else:
            row = view[:, index:index + 1].reshape(hidden).to(device, torch.float64)
        return _finite(row, name)

    operands = list(f.get("coactive_operands").items())
    for start in range(0, len(operands), 128):
        block = torch.stack([constraint(item) for item in operands[start:start + 128]])
        norms = torch.linalg.vector_norm(block, dim=1, keepdim=True)
        block /= torch.where(norms == 0, 1, norms)
        gram.addmm_(block.T, block)
    complement = None
    if operands:
        eigen, basis = torch.linalg.eigh(gram)
        complement = basis[:, eigen <= float(eigen[-1]) * eig_eps].contiguous()
        if complement.shape[1] < rank:
            raise ValueError("co-active operands leave insufficient residual rank")

    def word_blocks():
        # Bound the decoded FP64 weight slab independently of physical vocabulary.
        rows = max(1, (8 << 20) // (hidden * 8))
        for start in range(0, vocab, rows):
            block = words[start:min(start + rows, vocab), :].to(device, torch.float64)
            yield start, _finite(block * final_gain, "compensated word weights")

    gram.zero_()
    for _, block in word_blocks():
        gram.addmm_(block.T, block)
    reduced = gram if complement is None else complement.T @ gram @ complement
    energies, basis = torch.linalg.eigh(reduced)
    if complement is not None:
        basis = complement @ basis
    directions = _canonical_directions(energies.cpu(), basis, rank, eig_eps * float(energies.abs().max())).float()
    unit = directions.double()
    if not torch.allclose(unit.T @ unit, torch.eye(rank, device=device, dtype=unit.dtype), atol=1e-5, rtol=0):
        raise ValueError("emitted frame lost orthonormality")
    # Use the deployed bootstrap multiply/divide order, including storage roundoff.
    deployed = (directions * amplitude / probes).bfloat16().double() * (probes / amplitude)
    if not torch.isfinite(deployed).all() or (torch.linalg.vector_norm(deployed, dim=0) == 0).any():
        raise ValueError("BF16 producer cannot represent the proposed frame")
    max_producer_overlap = 0.0
    max_consumer_overlap = 0.0
    for item in operands:
        row = constraint(item)
        length = torch.linalg.vector_norm(row)
        if not length:
            continue
        row /= length
        if float((row @ unit).abs().max()) > 1e-5:
            raise ValueError("proposed frame intersects a co-active operand")
        if item.get("kind").text() == "reader":
            max_producer_overlap = max(max_producer_overlap, float((row @ deployed).abs().max()))
        else:
            for g in consumer_gains:
                # The stored reader consumes the checkpoint's gain-scaled input.
                effective = (unit / g[:, None]).bfloat16().double() * g[:, None]
                max_consumer_overlap = max(max_consumer_overlap, float((row @ effective).abs().max()))
    if max(max_producer_overlap, max_consumer_overlap) > coactive_bound:
        raise ValueError(f"BF16 co-active projection exceeds {coactive_bound}: "
                         f"producer={max_producer_overlap}, consumer={max_consumer_overlap}")
    reader_norm = 0.0
    for gain_vector in consumer_gains:
        reader = unit / gain_vector[:, None]
        # Bound the actual stored reader too; Rust widens slots with BF16 rows.
        reader_norm = max(reader_norm, float(torch.linalg.vector_norm(reader, dim=0).max()),
                          float(torch.linalg.vector_norm(reader.bfloat16().double(), dim=0).max()))
    if reader_norm > max_norm:
        raise ValueError(f"gain-compensated reader norm {reader_norm} exceeds {max_norm}")
    # Reserve the darkest usable direction for the reference before allocating
    # data lanes. A co-active constraint can rule it out completely; silently
    # promoting the second singular mode would change the declared aperture.
    ambient = energies if complement is None else torch.linalg.eigvalsh(gram)
    tolerance = eig_eps * float(ambient.abs().max())
    next_band = ambient[ambient > ambient[0] + tolerance]
    rayleigh = (unit * (gram @ unit)).sum(dim=0).clamp_min(0.)
    if complement is not None and len(next_band) and rayleigh[0] >= next_band[0] - tolerance:
        raise ValueError("co-active operands exclude the bottom reference band")
    nominal = torch.zeros(rank, dtype=unit.dtype, device=device)
    physical = torch.full_like(nominal, -1.)
    worst_tokens = torch.zeros(rank, dtype=torch.long, device=device)
    for start, block in word_blocks():
        nominal = torch.maximum(nominal, (block @ unit).abs().amax(dim=0))
        peak, ids = (block @ deployed).abs().max(dim=0)
        worst_tokens = torch.where(peak > physical, ids + start, worst_tokens)
        physical = torch.maximum(physical, peak)
    nominal_max = float(nominal.max())
    physical_max, axis = physical.max(dim=0)
    physical_max, worst_id = float(physical_max), int(worst_tokens[axis])
    for i in range(rank):
        if max(float(nominal[i]), float(physical[i])) > bound:
            label = "reference" if i == 0 else f"data wire {i}"
            raise ValueError(f"{label} word projection exceeds registered bound {bound}: "
                             f"linear={float(nominal[i])}, BF16={float(physical[i])}, token={int(worst_tokens[i])}")
    rows = directions.T.cpu().tolist()
    return {
        "frame": {"claim": "checked_low_leakage", "rail": rows[0], "wires": rows[1:]},
        "max_abs_word_projection": nominal_max, "max_bf16_word_projection": physical_max,
        "largest_token_id": worst_id, "max_reader_norm": reader_norm,
        "max_bf16_producer_coactive_projection": max_producer_overlap,
        "max_bf16_consumer_coactive_projection": max_consumer_overlap,
        "ambient_min_singular": float(ambient[0].clamp_min(0.).sqrt()),
        "direction_evidence": [
            {"index": i, "role": "reference" if i == 0 else "data",
             "word_projection_l2": float(rayleigh[i].sqrt()),
             "max_bf16_word_projection": float(physical[i]), "largest_token_id": int(worst_tokens[i])}
            for i in range(rank)
        ],
    }


@torch.inference_mode()
def propose_frame(request_path, response_path, checkpoint, *, device=None):
    if checkpoint is None:
        raise ValueError("rail frame proposal requires a local --checkpoint")
    raw = request_path.read_bytes()
    request = Field(parse_json(raw, request_path)).obj()
    identity = compute_installed_substrate(checkpoint)
    if identity != request["baseline"]:
        raise ValueError("frame baseline inventory differs from the registered checkpoint")
    with ExitStack() as stack:
        response = _frame(request, checkpoint, stack, torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")))
    if compute_installed_substrate(checkpoint) != identity:
        raise ValueError("baseline changed during frame proposal")
    response.update(request_sha256=hashlib.sha256(raw).hexdigest(), baseline_sha256=identity["sha256"])
    response_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=response_path.parent) as stream:
        stream.write(_json(response).encode())
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, response_path)
