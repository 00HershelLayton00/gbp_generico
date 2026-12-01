"""
Ejemplo 03 -- Ciclo 4: Bethe (aristas) vs junction tree (clusters).
==================================================================

El mismo modelo se resuelve con dos elecciones de regiones:

- Bethe: regiones externas = aristas del ciclo. Es aproximado porque el region
  graph hereda el ciclo.
- Junction tree: dos clusters que se solapan, (0,1,2) y (0,2,3), con separador
  (0,2). El region graph es un arbol -> exacto.

Leccion: elegir regiones = elegir que lazos se "rompen". No se toca el motor,
solo la lista de regiones.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp import (Factor, RegionGraph, edge_regions, exact_logZ,
                 exact_marginals, solve)


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def build_ciclo_ising(n, seed=10):
    variables = tuple(range(n))
    domain = {v: 2 for v in variables}
    rng = random.Random(seed)

    campos = {i: rng.uniform(-2.0, 2.0) for i in range(n)}
    edges = [(i, (i + 1) % n) for i in range(n)]
    acoples = {e: rng.uniform(-2.0, 2.0) for e in edges}

    factors = []
    for i in range(n):
        h = campos[i]
        factors.append(Factor(
            (i,), lambda x, h=h: math.exp(h * (2 * x[0] - 1)),
            name=f"campo{i}",
        ))
    for (i, j) in edges:
        J = acoples[(i, j)]
        factors.append(Factor(
            (i, j),
            lambda x, J=J: math.exp(J * (2 * x[0] - 1) * (2 * x[1] - 1)),
            name=f"acople{i}{j}",
        ))
    return variables, domain, factors, edges


def resumen(nombre, rg, ex, ex_lnZ):
    res = solve(rg, iters=5000, tol=1e-12)
    err = sum(tv(res.marginal(v), ex[v]) for v in rg.variables) / len(rg.variables)
    print(f"\n  [{nombre}]")
    print(f"    regiones externas = {rg.outer_regions}")
    print(f"    todas las regiones = {rg.regions}")
    print(f"    c_R = {[round(c, 2) for c in rg.c]}")
    print(f"    convergido = {res.converged}   iteraciones = {res.iterations}")
    print(f"    F_GBP = {res.free_energy:+.8f}   -ln Z = {-ex_lnZ:+.8f}   "
          f"error F = {abs(res.free_energy + ex_lnZ):.2e}")
    print(f"    TV media marginales = {err:.2e}")


def main():
    n = 4
    variables, domain, factors, edges = build_ciclo_ising(n)

    # Referencia exacta (se puede construir con cualquier region graph).
    rg_ref = RegionGraph(variables, domain, factors)
    ex = exact_marginals(rg_ref)
    ex_lnZ = exact_logZ(rg_ref)

    print("=" * 72)
    print("Ciclo de 4 nodos (modelo de Ising aleatorio, seed=10)")
    print("=" * 72)
    print(f"exacto: -ln Z = {-ex_lnZ:+.8f}")
    print(f"marginales exactas = "
          f"{ {v: [round(x, 3) for x in ex[v]] for v in variables} }")

    rg_bethe = RegionGraph(variables, domain, factors, edge_regions(edges))
    rg_jt = RegionGraph(variables, domain, factors, [(0, 1, 2), (0, 2, 3)])

    resumen("Bethe (aristas)", rg_bethe, ex, ex_lnZ)
    resumen("Junction tree (clusters)", rg_jt, ex, ex_lnZ)

    print("\nLeccion: Bethe rompe el ciclo solo con las aristas y queda")
    print("aproximado; dos clusters solapados forman un arbol de regiones y")
    print("dan el resultado exacto. Es la jerarquia Bethe -> clusters.")


if __name__ == "__main__":
    main()
