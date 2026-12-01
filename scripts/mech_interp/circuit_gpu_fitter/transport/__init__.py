"""Checkpoint-measured finite-difference and NoPE attention kernels."""
from .propagator import fit_laminar_transport_basis, propagate_aux_entries_with_transport
from .relational_bridge import fit_relational_bridge
from .types import RelationalBridgeReceipt, RelationalMatchPair, TransportBasisReceipt
