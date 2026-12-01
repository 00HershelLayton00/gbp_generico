"""
Ejemplo 06 -- La aplicacion Ising.
=================================

`gbp.applications.ising` es un envoltorio fino del motor: construye los
`Factor` de un modelo de Ising/MRF por pares y llama a `RegionGraph` + `solve`.
Sirve de plantilla para escribir tus propias aplicaciones.

Se prueba en un arbol (Bethe exacto) y en una rejilla (Bethe vs plaquetas).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp import exact_logZ, exact_marginals
from gbp.applications import ising
from gbp.graphs import grid_edges, grid_plaquettes, random_tree


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def evaluar(nombre, n, edges, regions, fields):
    rg, res = ising.run_ising(
        n, edges, regions=regions, beta=1.0, fields=fields,
        iters=10000, tol=1e-12,
    )
    ex = exact_marginals(rg)
    err = max(tv(res.marginal(v), ex[v]) for v in rg.variables)
    print(f"  {nombre:<22} regiones={rg.R:<3} convergido={str(res.converged):<5} "
          f"F={res.free_energy:+.6f}  -lnZ={-exact_logZ(rg):+.6f}  TV={err:.2e}")
    return rg, res


def main():
    print("=" * 72)
    print("Aplicacion Ising: gbp.applications.ising")
    print("=" * 72)

    print("\nArbol aleatorio de 6 nodos (Bethe debe ser exacto):")
    n = 6
    edges = random_tree(n, seed=1)
    evaluar("Bethe (arbol)", n, edges, None, fields=0.3)

    print("\nRejilla 3x3 (Bethe vs plaquetas):")
    n = 9
    edges = grid_edges(3, 3)
    evaluar("Bethe (aristas)", n, edges, None, fields=0.2)
    evaluar("Plaquetas", n, edges, grid_plaquettes(3, 3), fields=0.2)

    print("\nLa aplicacion solo aporta `build_ising` (factores) y `run_ising`")
    print("(RegionGraph + solve). Todo el algoritmo vive en gbp.core.")


if __name__ == "__main__":
    main()
