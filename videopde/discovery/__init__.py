"""Stage 3: PDE discovery via SINDy sparse regression."""

from videopde.discovery.library import (
    CandidateLibrary,
    get_navier_stokes_ground_truth,
    get_vorticity_ns_ground_truth,
)
from videopde.discovery.sindy import DiscoveredPDE, SINDyDiscoverer, subsample_data
from videopde.discovery.symbolic import SymbolicOutput, compute_complexity

__all__ = [
    "CandidateLibrary",
    "get_navier_stokes_ground_truth",
    "get_vorticity_ns_ground_truth",
    "DiscoveredPDE",
    "SINDyDiscoverer",
    "subsample_data",
    "SymbolicOutput",
    "compute_complexity",
]
