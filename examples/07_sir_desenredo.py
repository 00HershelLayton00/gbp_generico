"""
Ejemplo 07 -- SIR: factor graph ingenuo vs desenredo (dual).
============================================================

Modelo SIR por tiempos de activacion (Altarelli et al.). Cada nodo tiene un
tiempo t_i; t_i=0 con prob. gamma (semilla) o t_i = 1 + min(t_vecinos) con
prob. 1-gamma.

Dos factor graphs:

- `build_naive`: variables t_i y un factor psi_i por nodo sobre (t_i, vecinos).
  En una red que es un arbol, este factor graph tiene ciclos 4 (dos nodos
  vecinos comparten el par (t_i, t_j)) -> Bethe NO es exacto.

- `build_dual` (desenredo): una variable por arista y_e = (t_u, t_v) y un factor
  por nodo sobre sus aristas incidentes. Si la red es un arbol, el factor graph
  dual tambien lo es -> Bethe EXACTO.

Este es el puente con la tesis: el truco de replicar variables es este dual.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp.applications import sir


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def margen_dual(res, n, inc, tmax):
    return {i: sir.dual_node_marginal(res, i, inc, tmax) for i in range(n)}


def report(nombre, marg, ex, res):
    err = sum(tv(marg[i], ex[i]) for i in range(len(ex))) / len(ex)
    print(f"  {nombre:<12} convergido={str(res.converged):<5} "
          f"consistencia={res.consistency:.1e}  TV media(t_i)={err:.2e}")
    return err


def comparar(nombre_red, n, edges, tmax=3):
    print(f"\n{nombre_red}:")
    ex = sir.exact_marginals(n, edges, tmax=tmax)

    rg_n, res_n = sir.run_naive(n, edges, tmax=tmax, iters=5000, tol=1e-12)
    rg_d, res_d, edges_d, inc = sir.run_dual(n, edges, tmax=tmax,
                                             iters=5000, tol=1e-12)

    report("ingenuo", res_n.marginals(), ex, res_n)
    report("desenredo", margen_dual(res_d, n, inc, tmax), ex, res_d)


def main():
    print("=" * 72)
    print("SIR: ingenuo vs desenredo (gamma=0.3, tmax=3)")
    print("=" * 72)

    comparar("Red = camino de 5 nodos (es un arbol)", 5, sir.path(5))
    comparar("Red = ciclo de 4 nodos (los dos aproximados)", 4, sir.cycle(4))

    print("\nLeccion: en un arbol el desenredo (Bethe dual) es exacto y el")
    print("factor graph ingenuo no. En ciclos ambos son aproximados: ahi")
    print("entrarian regiones de ciclo (Kikuchi) sobre el dual.")


if __name__ == "__main__":
    main()
