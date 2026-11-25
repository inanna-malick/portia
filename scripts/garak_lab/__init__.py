"""Garak epistemic weight-surgery, evaluation, and 6-organ GPU lab support package."""
from __future__ import annotations

import sys

from .capture import (
    boundary_specs,
    epistemic_readout,
    model_capture,
    rust_cli_bridge,
)
from .scoring import (
    bundle_splits,
    eval_lib,
    inline_spans,
    lexical_stance,
    semantic_nli_judge,
)

for _sub_name, _sub_mod in (
    ("boundary_specs", boundary_specs),
    ("epistemic_readout", epistemic_readout),
    ("model_capture", model_capture),
    ("rust_cli_bridge", rust_cli_bridge),
    ("bundle_splits", bundle_splits),
    ("eval_lib", eval_lib),
    ("inline_spans", inline_spans),
    ("lexical_stance", lexical_stance),
    ("semantic_nli_judge", semantic_nli_judge),
):
    sys.modules.setdefault(f"{__name__}.{_sub_name}", _sub_mod)

__all__ = [
    "boundary_specs",
    "bundle_splits",
    "epistemic_readout",
    "eval_lib",
    "inline_spans",
    "lexical_stance",
    "model_capture",
    "rust_cli_bridge",
    "semantic_nli_judge",
]
