"""
Ejemplo 02 -- En un arbol, Bethe es exacto.
===========================================

Camino de 5 variables binarias con campos locales y acoplamientos (modelo de
Ising). Se resuelve con el region graph por defecto (modo factor = Bethe sobre
el factor graph) y se compara con la enumeracion exacta.

Leccion: si el factor graph es un arbol, GBP/PTC da las marginales y la energia
libre exactas. Esto es la base sobre la que funciona el "desenredo" del SIR.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp import Factor, RegionGraph, exact_logZ, exact_marginals, solve


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def build_path_ising(n, campos, acoples):
    """Factores de Ising: exp(h*s_i) y exp(J*s_i*s_j) con s = 2x - 1."""
    variables = tuple(range(n))
    domain = {v: 2 for v in variables}
    factors = []

    for i in range(n):
        h = campos[i]
        factors.append(Factor(
            (i,),
            lambda x, h=h: math.exp(h * (2 * x[0] - 1)),
            name=f"campo{i}",
        ))

    for k in range(n - 1):
        J = acoples[k]
        factors.append(Factor(
            (k, k + 1),
            lambda x, J=J: math.exp(J * (2 * x[0] - 1) * (2 * x[1] - 1)),
            name=f"acople{k}{k + 1}",
        ))

    return variables, domain, factors


def main():
    n = 5
    campos = [0.4, -0.3, 0.2, 0.0, 0.5]
    acoples = [0.8, -0.4, 0.6, 0.9]

    variables, domain, factors = build_path_ising(n, campos, acoples)
    rg = RegionGraph(variables, domain, factors)

    print("=" * 72)
    print("Modelo: camino de 5 nodos (factor graph = arbol)")
    print("=" * 72)
    print(f"factores = {[f.name for f in factors]}")
    print(f"modo = {rg.mode!r}   regiones = {rg.R}")
    print(f"c_R = {[round(c, 2) for c in rg.c]}")
    print("\nEn modo factor hay una region por factor y una por variable; los")
    print("numeros de conteo de Moebius compensan los solapamientos.")

    res = solve(rg, iters=5000, tol=1e-13)
    ex = exact_marginals(rg)

    print()
    print(f"convergido = {res.converged}   iteraciones = {res.iterations}")
    print("\n  variable   GBP                          exacto                       TV")
    print("  " + "-" * 74)
    peor = 0.0
    for v in variables:
        m = res.marginal(v)
        e = ex[v]
        err = tv(m, e)
        peor = max(peor, err)
        print(f"  x{v:<8} {str([round(x, 4) for x in m]):<28} "
              f"{str([round(x, 4) for x in e]):<28} {err:.2e}")

    print()
    print(f"  F_GBP  = {res.free_energy:+.10f}")
    print(f"  -ln Z  = {-exact_logZ(rg):+.10f}")
    print(f"  error maximo en marginales = {peor:.2e}")
    print("\nLeccion: en un arbol el resultado es exacto (TV ~ 0, F = -ln Z).")


if __name__ == "__main__":
    main()
