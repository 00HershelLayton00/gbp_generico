"""
Ejemplo 04 -- Rejilla 3x3: Bethe vs Kikuchi (plaquetas).
=======================================================

En una rejilla no hay junction tree pequeno; se compara:

- Bethe: regiones = aristas (rapido, aproximado).
- Kikuchi: regiones = plaquetas 2x2 (mas caro, corrige los lazos de la rejilla).

Se mira la energia libre y el tamano de las regiones (coste). La mejora no esta
garantizada en general: depende del modelo y de las regiones elegidas.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp import (Factor, RegionGraph, edge_regions, exact_logZ,
                 exact_marginals, solve)
from gbp.graphs import grid_edges, grid_plaquettes


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def build_rejilla_ising(rows, cols, seed=0):
    n = rows * cols
    variables = tuple(range(n))
    domain = {v: 2 for v in variables}
    edges = grid_edges(rows, cols)
    rng = random.Random(seed)

    factors = []
    for v in variables:
        h = rng.uniform(-2.0, 2.0)
        factors.append(Factor(
            (v,), lambda x, h=h: math.exp(h * (2 * x[0] - 1)),
            name=f"campo{v}",
        ))
    for (i, j) in edges:
        J = rng.uniform(-2.0, 2.0)
        factors.append(Factor(
            (i, j),
            lambda x, J=J: math.exp(J * (2 * x[0] - 1) * (2 * x[1] - 1)),
            name=f"acople{i}{j}",
        ))
    return variables, domain, factors, edges


def resumen(nombre, rg, ex, ex_lnZ):
    res = solve(rg, iters=10000, tol=1e-12)
    tam_max = max(rg.region_size(r) for r in range(rg.R))
    err = sum(tv(res.marginal(v), ex[v]) for v in rg.variables) / len(rg.variables)
    print(f"\n  [{nombre}]")
    print(f"    regiones = {rg.R}   estados max por region = {tam_max}")
    print(f"    c_R = {[round(c, 2) for c in rg.c]}")
    print(f"    convergido = {res.converged}   iteraciones = {res.iterations}")
    print(f"    F_GBP = {res.free_energy:+.8f}   -ln Z = {-ex_lnZ:+.8f}   "
          f"error F = {abs(res.free_energy + ex_lnZ):.2e}")
    print(f"    TV media marginales = {err:.2e}")


def main():
    rows = cols = 3
    variables, domain, factors, edges = build_rejilla_ising(rows, cols, seed=0)

    rg_ref = RegionGraph(variables, domain, factors)
    ex = exact_marginals(rg_ref)
    ex_lnZ = exact_logZ(rg_ref)

    print("=" * 72)
    print("Rejilla 3x3 (Ising aleatorio, seed=0)")
    print("=" * 72)
    print(f"variables = {len(variables)}   aristas = {len(edges)}")
    print(f"exacto: -ln Z = {-ex_lnZ:+.8f}")

    rg_bethe = RegionGraph(variables, domain, factors, edge_regions(edges))
    rg_kikuchi = RegionGraph(variables, domain, factors,
                             grid_plaquettes(rows, cols))

    resumen("Bethe (aristas)", rg_bethe, ex, ex_lnZ)
    resumen("Kikuchi (plaquetas 2x2)", rg_kikuchi, ex, ex_lnZ)

    print("\nLeccion: las plaquetas anaden regiones grandes (mas coste) para")
    print("corregir los lazos de la rejilla. El motor no cambio: solo regions.")


if __name__ == "__main__":
    main()
