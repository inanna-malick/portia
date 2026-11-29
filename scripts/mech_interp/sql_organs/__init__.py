"""Checkpoint-specific SQL v5 organ solvers over a frozen Rust circuit plan."""


def _project_orth(vec, basis, *, require_direction=None):
    """Project in double precision before normalizing the residual in float32."""
    from torch.nn.functional import normalize

    residual = vec.double()
    if basis.numel():
        residual = residual - basis.T @ (basis @ residual)
    if require_direction and not residual.norm().item() > 1e-6 * max(1.0, vec.norm().item()):
        raise ValueError(f'{require_direction} write direction collapsed after projection')
    return normalize(residual.float(), dim=0)
