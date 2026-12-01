"""
Ejemplo 05 -- Cargar un modelo desde JSON.
==========================================

El motor no necesita Python para describir un modelo: `model_from_json` lee una
especificacion con variables, dominios, factores (tablas) y regiones opcionales.
Aqui se carga `gbp/data/ising_ciclo4.json` (ciclo de 4 con campos y acoples).

El JSON es el mismo formato que acepta `model_from_spec` (ver `gbp/core.py`).
Cambia el fichero y el motor hara otra cosa sin tocar codigo.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbp import exact_logZ, exact_marginals, model_from_json, solve


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def main():
    ruta = Path(__file__).resolve().parents[1] / "gbp" / "data" / "ising_ciclo4.json"
    rg = model_from_json(ruta)

    print("=" * 72)
    print(f"Modelo cargado desde: {ruta.name}")
    print("=" * 72)
    print(f"modo             = {rg.mode!r}")
    print(f"variables        = {rg.variables}")
    print(f"dominios         = {rg.domain}")
    print(f"factores         = {[f.name for f in rg.factors]}")
    print(f"regiones externas= {rg.outer_regions}")
    print(f"todas las regiones = {rg.regions}")
    print(f"c_R              = {[round(c, 2) for c in rg.c]}")

    res = solve(rg, iters=5000, tol=1e-12)
    ex = exact_marginals(rg)

    print()
    print(f"convergido = {res.converged}   iteraciones = {res.iterations}")
    print(f"F_GBP = {res.free_energy:+.8f}   -ln Z = {-exact_logZ(rg):+.8f}")
    print()
    print("  variable   GBP                          exacto                       TV")
    print("  " + "-" * 74)
    for v in rg.variables:
        m = res.marginal(v)
        e = ex[v]
        print(f"  x{v:<8} {str([round(x, 4) for x in m]):<28} "
              f"{str([round(x, 4) for x in e]):<28} {tv(m, e):.2e}")

    print("\nFormato minimo de un JSON:")
    print("""  {
    "variables": [0, 1, 2],
    "domain": 2,
    "factors": [
      {"name": "J01", "scope": [0, 1],
       "table": {"0,0": 2.0, "0,1": 1.0, "1,0": 1.0, "1,1": 2.0}}
    ],
    "regions": [[0, 1], [1, 2]]
  }""")
    print("\nSin la clave 'regions' se usa el modo factor (Bethe).")


if __name__ == "__main__":
    main()
