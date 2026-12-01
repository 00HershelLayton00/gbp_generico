"""
Ejemplo 01 -- Factor, RegionGraph, numeros de conteo y creencias.
==================================================================

Objetivo: entender las estructuras de datos del motor con el modelo mas
pequeno posible. Cadena de 3 variables binarias con dos factores por pares.

    x0 --psi01-- x1 --psi12-- x2

Aqui NO hay ciclos, asi que Bethe (modo factor) debe reproducir la solucion
exacta. El interes esta en ver como se construye el region graph y como los
numeros de conteo c_R reparten el peso de cada region.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp import Factor, RegionGraph, exact_logZ, exact_marginals, solve


def tabla_ferro(a_igual=2.0, a_distinto=1.0):
    """Potencial por pares: favorece que las dos variables coincidan."""
    return {(a, b): (a_igual if a == b else a_distinto)
            for a in range(2) for b in range(2)}


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def main():
    variables = (0, 1, 2)
    domain = {v: 2 for v in variables}
    factors = [
        Factor((0, 1), tabla_ferro(), name="psi01"),
        Factor((1, 2), tabla_ferro(), name="psi12"),
    ]

    rg = RegionGraph(variables, domain, factors)

    print("=" * 72)
    print("1) Estructura del region graph")
    print("=" * 72)
    print(f"variables = {variables}   dominios = {domain}")
    print(f"modo      = {rg.mode!r}")
    print(f"regiones  = {rg.R}")
    print()
    print("  region   scope        factores asignados     c_R")
    print("  " + "-" * 55)
    for r, scope in enumerate(rg.regions):
        nombres = [rg.factors[i].name for i in rg.rfacs[r]] or ["(variable)"]
        print(f"  R{r:<6}  {str(scope):<12} {str(nombres):<21} {rg.c[r]:+.2f}")

    print("\n  Arcos (padre -> hijo):")
    print(f"    {rg.edges}")

    print("\n  Pesos por variable (deben sumar 1):")
    for v in variables:
        peso = sum(rg.c[r] for r in range(rg.R) if v in rg.regions[r])
        print(f"    variable {v}: suma de c_R = {peso:+.3f}")

    print()
    print("=" * 72)
    print("2) Resolucion con GBP/PTC")
    print("=" * 72)
    res = solve(rg, iters=2000, tol=1e-12)
    print(f"convergido = {res.converged}   iteraciones = {res.iterations}   "
          f"residual = {res.residual:.2e}")
    print(f"consistencia (max |margen(b_r) - b_s|) = {res.consistency:.2e}")

    print("\n  Creencias de region b_R(x_R):")
    for r, scope in enumerate(rg.regions):
        creencia = {a: round(p, 4) for a, p in res.region_beliefs[r].items()}
        print(f"    R{r} {scope}: {creencia}")

    print("\n  Marginales de variables:")
    ex = exact_marginals(rg)
    for v in variables:
        m = res.marginal(v)
        print(f"    P(x{v}) GBP={[round(x, 4) for x in m]}  "
              f"exacto={[round(x, 4) for x in ex[v]]}  TV={tv(m, ex[v]):.2e}")

    print("\n  Energia libre:")
    print(f"    F_GBP   = {res.free_energy:+.8f}")
    print(f"    -ln Z   = {-exact_logZ(rg):+.8f}")
    print("    (en un arbol coincide: Bethe es exacto)")


if __name__ == "__main__":
    main()
