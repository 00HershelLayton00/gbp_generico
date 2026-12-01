"""
gbp.applications.ising -- modelo de Ising / MRF por pares.

Variables binarias x_v in {0,1}; spin s_v = 2*x_v - 1. Potencial::

    exp( beta * sum_{(u,v)} J_uv * s_u * s_v + beta * sum_v h_v * s_v )

Se construye como una lista de `Factor` y se resuelve con el motor GBP:

    - En un arbol, Bethe (regiones = aristas) es EXACTO.
    - En una rejilla/grafo con ciclos, Bethe es aproximado; anadir plaquetas
      (clusters) cambia la aproximacion sin tocar el motor.

Uso::

    from gbp.applications import ising
    rg, res = ising.run_ising(6, [(0,1),(1,2),(2,3),(3,4),(4,5)], beta=1.0)
    print(res.marginals())
"""

import math

from ..core import Factor, RegionGraph, exact_logZ, exact_marginals, solve
from ..graphs import grid_edges, grid_plaquettes, path_edges, random_tree


def _lookup(table, u, v, default):
    if table is None:
        return default
    if isinstance(table, (int, float)):
        return float(table)
    if (u, v) in table:
        return float(table[(u, v)])
    if (v, u) in table:
        return float(table[(v, u)])
    if frozenset((u, v)) in table:
        return float(table[frozenset((u, v))])
    return default


def build_ising(n, edges, beta=1.0, couplings=None, fields=None, variables=None):
    """Devuelve (variables, domain, factors) del modelo de Ising."""
    if variables is None:
        variables = tuple(range(n))
    domain = {v: 2 for v in variables}

    factors = []
    for (u, v) in edges:
        J = _lookup(couplings, u, v, 1.0)

        def pot_edge(x, J=J, beta=beta):
            s_u = 2 * x[0] - 1
            s_v = 2 * x[1] - 1
            return math.exp(beta * J * s_u * s_v)

        factors.append(Factor((u, v), pot_edge, name=f"J({u},{v})"))

    for v in variables:
        if fields is None:
            h = 0.0
        elif isinstance(fields, (int, float)):
            h = float(fields)
        else:
            h = float(fields.get(v, 0.0))
        if h == 0.0:
            continue

        def pot_field(x, h=h, beta=beta):
            return math.exp(beta * h * (2 * x[0] - 1))

        factors.append(Factor((v,), pot_field, name=f"h{v}"))

    return variables, domain, factors


def run_ising(n, edges, regions=None, beta=1.0, couplings=None, fields=None,
              variables=None, **solve_kwargs):
    """Construye y resuelve el modelo. Devuelve (rg, res)."""
    variables, domain, factors = build_ising(
        n, edges, beta=beta, couplings=couplings, fields=fields,
        variables=variables)
    rg = RegionGraph(variables, domain, factors, regions)
    res = solve(rg, **solve_kwargs)
    return rg, res


def _tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def _prueba(nombre, n, edges, regions, fields):
    rg, res = run_ising(n, edges, regions=regions, beta=1.0,
                        fields=fields, iters=5000, tol=1e-12)
    ex = exact_marginals(rg)
    err = max(_tv(res.marginal(v), ex[v]) for v in rg.variables)
    print(f"  {nombre:<22} R={rg.R:<3} converged={str(res.converged):<5} "
          f"F={res.free_energy:+.5f}  -lnZ={-exact_logZ(rg):+.5f}  TV={err:.2e}")
    return rg, res


def main():
    print("=== Aplicacion 1: Ising ===")

    print("\nArbol (Bethe debe ser exacto):")
    edges = random_tree(6, seed=1)
    _prueba("Bethe (arbol)", 6, edges, None, fields=0.3)

    print("\nRejilla 3x3 (Bethe vs plaquetas):")
    edges = grid_edges(3, 3)
    _prueba("Bethe (aristas)", 9, edges, None, fields=0.2)
    _prueba("Plaquetas", 9, edges, grid_plaquettes(3, 3), fields=0.2)

    print("\nCadena (Bethe exacto):")
    _prueba("Bethe (cadena)", 5, path_edges(5), None, fields=0.0)


if __name__ == "__main__":
    main()
