"""Fit four physical DeltaNet readers on scoped, paired semantic interventions."""

import torch

from .wire import members


def _selected_twins(selectors, prefix, twin_ids):
    selected = tuple(
        dict.fromkeys(
            idx for role, indices in vars(selectors).items() if role.startswith(prefix) for idx in indices
        )
    )
    if any(i >= len(twin_ids) for i in selected):
        raise ValueError("semantic twin selector exceeds the physical row table")
    pairs = {}
    for i in selected:
        pairs.setdefault(int(twin_ids[i]), []).append(i)
    if any(len(rows) != 2 for rows in pairs.values()):
        raise ValueError("every selected semantic twin requires both measured arms in the same fold")
    return pairs


def fit_dark_control(stage, data):
    # The residual readout is consumed and verified by the native publisher.
    if data.keys() - {"readout"} != {"activations", "frame", "targets", "twin_ids"}:
        raise ValueError("semantic dark-control input roles mismatch")
    members(stage.kernel, {"kind", "ridge", "margin"})
    ridge = stage.kernel.get("ridge").number()
    margin = stage.kernel.get("margin").number()
    if ridge <= 0 or margin < 1:
        raise ValueError("semantic control requires positive ridge and signed margin >= 1")
    rows, frame, y, ids = (data[k] for k in ("activations", "frame", "targets", "twin_ids"))
    if rows.ndim != 2 or not rows.is_floating_point() or frame.ndim != 2 or not frame.is_floating_point():
        raise ValueError("semantic reader requires physical activations and a floating dark frame")
    if frame.shape[1] != rows.shape[1] or not len(frame) or len(frame) > rows.shape[1]:
        raise ValueError("dark frame does not fit the physical hidden space")
    if y.shape != (len(rows), 4) or ids.shape != (len(rows),) or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("misaligned semantic twin IDs or four-column target table")
    if not torch.all(y[:, [0, 2]].abs() == 1) or not torch.all(y[:, 3] == 1):
        raise ValueError("write/read require signed targets and the physical rail must be positive")
    latch = y[:, 1]
    if not torch.all(torch.where(y[:, 0] > 0, latch.abs() == 1, latch == 0)):
        raise ValueError("asserted writes require signed latch/clear targets and disarmed writes require zero")
    frame = frame.double()
    gram = frame @ frame.T
    if not torch.allclose(
        gram, torch.eye(len(frame), device=frame.device, dtype=frame.dtype), atol=1e-4, rtol=1e-4
    ):
        raise ValueError("declared dark-control frame lacks orthonormal rows")
    fit = _selected_twins(stage.selectors, "fit_", ids)
    guard = _selected_twins(stage.selectors, "guard_", ids)
    if not fit or fit.keys() & guard.keys():
        raise ValueError("missing fit twins or shared semantic twin ID across fit and guard")
    first, second = (list(x) for x in zip(*fit.values()))
    bf16_rows = rows.to(torch.bfloat16)
    x = bf16_rows.double() @ frame.T
    target = y.double().clone()
    # The signed detector target is a fit amplitude. The transported reference is unit-normalized.
    target[:, [0, 2]] *= margin
    controls = []
    for col in range(4):
        # Absolute equations retain the stock operating point and the constant positive rail.
        # A matched difference adds the measured semantic intervention without a learned bias.
        physical = first + second
        active = target[physical, col] != 0
        a, b = x[physical][active], target[physical, col][active]
        if col != 3 and (not (b > 0).any() or not (b < 0).any()):
            raise ValueError(f"semantic channel {col} lacks signed fit support")
        paired = (target[first, col] != 0) & (target[second, col] != 0)
        a = torch.cat([a, (x[first] - x[second])[paired]])
        b = torch.cat([b, (target[first, col] - target[second, col])[paired]])
        if a.shape[0] < a.shape[1]:
            normal = a @ a.T
            normal.diagonal().add_(ridge)
            reader = a.T @ torch.linalg.solve(normal, b)
        else:
            normal = a.T @ a
            normal.diagonal().add_(ridge)
            reader = torch.linalg.solve(normal, a.T @ b)
        controls.append((reader @ frame).float())
    controls = torch.stack(controls)
    deployed = bf16_rows @ controls.to(torch.bfloat16).T
    metrics = {"detector_fit_target": float(margin), "rail_fit_target": 1.0}
    for fold, pairs in (("fit", fit), ("guard", guard)):
        if not pairs:
            continue
        idx = [i for pair in pairs.values() for i in pair]
        truth, actual = y[idx], deployed[idx].float()
        for col, name in ((0, "write"), (2, "read")):
            metrics[f"{fold}_{name}_signed_min_bf16"] = float((actual[:, col] * truth[:, col]).min())
        metrics[f"{fold}_rail_min_bf16"] = float(actual[:, 3].min())
        on = truth[:, 0] > 0
        if on.any():
            metrics[f"{fold}_latch_max_abs_error_bf16"] = float((actual[on, 1] - truth[on, 1]).abs().max())
        metrics[f"{fold}_twin_count"] = float(len(pairs))
    return {"controls": controls}, metrics
