"""Checkpoint-specific SQL v5 organ solvers over a frozen Rust circuit plan."""


def _project_orth(vec, basis):
    """Project in double precision before normalizing the residual in float32."""
    from torch.nn.functional import normalize

    residual = vec.double()
    if basis.numel():
        residual = residual - basis.T @ (basis @ residual)
    return normalize(residual.float(), dim=0)
