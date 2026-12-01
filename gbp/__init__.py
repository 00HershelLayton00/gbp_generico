"""
gbp -- motor generico de Generalized Belief Propagation (GBP) con PTC.

Uso rapido::

    from gbp import Factor, RegionGraph, solve

    rg = RegionGraph(variables, domain, factors)   # Bethe sobre el factor graph
    res = solve(rg)
    res.marginal(v), res.free_energy, res.converged

Aplicaciones incluidas en `gbp.applications`:
    - ising : modelo de Ising / MRF por pares sobre un grafo arbitrario
    - sir   : SIR por tiempos de activacion y el truco de desenredo (dual)
"""

from .core import (
    Factor,
    GBPResult,
    RegionGraph,
    add_cluster,
    assignments,
    bethe_regions,
    edge_regions,
    exact_logZ,
    exact_marginals,
    model_from_json,
    model_from_spec,
    restrict,
    solve,
)

__all__ = [
    "Factor",
    "GBPResult",
    "RegionGraph",
    "add_cluster",
    "assignments",
    "bethe_regions",
    "edge_regions",
    "exact_logZ",
    "exact_marginals",
    "model_from_json",
    "model_from_spec",
    "restrict",
    "solve",
]

__version__ = "0.1.0"
