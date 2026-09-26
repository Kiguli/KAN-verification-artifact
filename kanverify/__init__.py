"""kanverify -- star-set reachability for Kolmogorov--Arnold Networks.

See ``docs/kan-vs-mlp-verification.md`` for what the architecture changes about
verification.
"""

from .kan import KAN, KANLayer
from .lpstatus import (LPFailure, lp_failures, lp_status_counts,
                       n_nonoptimal, reset_lp_status_counts)
from .reach import ReachStats, reach, reach_layer
from .relax import certified_range, parallel_relax, relax_cell, silu
from .spline import (bspline_basis, eval_piecewise_poly, knot_vector,
                     to_piecewise_poly)
from .star import Star, box_star
from .verify import (Result, empirical_output_bounds, falsify, hull,
                     output_bounds, verify_from_stars, verify_robustness)

__version__ = "0.1.0"

__all__ = [
    "KAN", "KANLayer",
    "Star", "box_star",
    "reach", "reach_layer", "ReachStats",
    "verify_robustness", "verify_from_stars", "falsify", "hull",
    "output_bounds", "empirical_output_bounds", "Result",
    "LPFailure", "lp_status_counts", "reset_lp_status_counts",
    "n_nonoptimal", "lp_failures",
    "silu", "certified_range", "parallel_relax", "relax_cell",
    "bspline_basis", "knot_vector", "to_piecewise_poly", "eval_piecewise_poly",
]
