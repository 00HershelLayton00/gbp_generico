# gbp — Generalized Belief Propagation genérico

Motor didáctico de **Generalized Belief Propagation (GBP)** con actualización
*Parent-to-Child* (PTC) sobre un *region graph* arbitrario, más dos aplicaciones
de ejemplo (Ising y SIR). Solo depende de la biblioteca estándar de Python
(>= 3.9), sin numpy ni scipy.

La idea central: el modelo se describe con **factores** y, opcionalmente,
**regiones**; el motor se encarga de los números de conteo de Möbius, los
mensajes PTC y la energía libre de Kikuchi. Cambiar las regiones cambia la
aproximación **sin tocar el motor**.

---

## Instalación y ejecución

Desde esta carpeta (`tesis/codigo/`):

```bash
# Opción A: instalar en modo editable
pip install -e .

# Opción B: usar el paquete sin instalar (los ejemplos ya ajustan sys.path)
python examples/01_factor_y_region.py
```

Tests (stdlib `unittest`):

```bash
python -m unittest discover -s tests -v
```

Todos los ejemplos, en orden:

```bash
for f in examples/0*.py; do echo "### $f"; python "$f"; done
```

---

## Estructura

```
codigo/
├─ pyproject.toml
├─ README.md
├─ gbp/
│  ├─ core.py            # Factor, RegionGraph, solve (PTC), exact_*
│  ├─ graphs.py          # caminos, ciclos, rejillas, árboles, G(n,p)
│  ├─ applications/
│  │  ├─ ising.py        # Ising/MRF por pares (envoltorio fino)
│  │  └─ sir.py          # SIR por tiempos + desenredo dual
│  └─ data/
│     └─ ising_ciclo4.json
├─ examples/             # ejemplos numerados, autocontenidos
└─ tests/                # unittest
```

### Ejemplos (orden recomendado)

| Fichero | Qué enseña |
|---|---|
| `01_factor_y_region.py` | Estructuras básicas: `Factor`, `RegionGraph`, `c_R`, creencias, marginales. |
| `02_bethe_arbol.py` | En un árbol, Bethe (modo factor) es **exacto**. |
| `03_ciclo_vs_junction.py` | Ciclo 4: Bethe vs *junction tree* (la jerarquía de regiones). |
| `04_rejilla_plaquetas.py` | Rejilla 3x3: Bethe vs Kikuchi (plaquetas) y coste de región. |
| `05_desde_json.py` | Cargar un modelo desde JSON (`gbp/data/`). |
| `06_ising.py` | Usar la aplicación Ising y comparar con la solución exacta. |
| `07_sir_desenredo.py` | SIR: factor graph ingenuo vs dual (desenredo) y exactitud en árbol. |

---

## Conceptos mínimos

- **Variable**: identificador ordenable (`int`, `str`, ...). Dominio discreto
  `domain[v] = q`, estados `0..q-1`.
- **Factor**: `Factor(scope, potential)`, donde `potential` es un `dict`
  `{asignación: valor}` o una función `f(asignación) -> valor`. Representa
  `ψ(x_scope)`.
- **Region graph**: DAG de regiones (conjuntos de variables) donde cada factor
  se asigna a una región que contiene su *scope*. Cada región `R` recibe un
  **número de conteo** `c_R` por Möbius (`c_R = 1 - Σ_{A ancestro} c_A`).
- **Energía libre de Kikuchi**: `F = Σ_R c_R [⟨E_R⟩ + H(b_R)]`, estimación de
  `-ln Z`.
- **PTC**: solo se propagan mensajes padre→hijo; los hijo→padre se reconstruyen
  desde las creencias.

### Dos modos de construir regiones

- `RegionGraph(variables, domain, factors)` → **modo factor** (Bethe sobre el
  factor graph): una región por factor y una por variable. Exacto si el factor
  graph es un árbol.
- `RegionGraph(variables, domain, factors, regions)` → **modo cluster**: las
  regiones dadas son los clusters externos; se añaden sus intersecciones como
  separadores y cada factor se asigna al cluster más pequeño que lo contiene.
  Sirve para aristas, triángulos, plaquetas, ciclos, *junction trees*, etc.

La aproximación es **exacta** cuando el region graph es un árbol (un único
cluster que cubre todo, un junction tree, o el factor graph de un árbol). En
grafos con ciclos es aproximada: esa es la jerarquía Bethe → aristas → ciclos.

---

## API rápida

```python
from gbp import Factor, RegionGraph, solve, exact_logZ, exact_marginals

factors = [
    Factor((0, 1), {(0, 0): 1.0, (0, 1): 0.5, (1, 0): 0.5, (1, 1): 1.0}),
    Factor((1,), {0: 0.8, 1: 1.2}),
]
rg = RegionGraph(variables=(0, 1), domain={0: 2, 1: 2}, factors=factors)
res = solve(rg, iters=2000, tol=1e-11, damping=0.0)

res.marginal(1)        # distribución marginal de la variable 1
res.marginals()        # dict var -> distribución
res.free_energy        # F_Kikuchi ≈ -ln Z
res.log_partition()    # -free_energy
res.converged, res.residual, res.consistency
```

Selección de regiones:

```python
from gbp import edge_regions, bethe_regions, add_cluster

rg_bethe  = RegionGraph(v, dom, facs, edge_regions(edges))   # aristas
rg_kikuchi = RegionGraph(v, dom, facs, plaquetas)             # clusters grandes
```

Carga desde JSON:

```python
from gbp import model_from_json, solve
rg = model_from_json("gbp/data/ising_ciclo4.json")
res = solve(rg)
```

---

## Relación con la tesis

El **truco de desenredo** del artículo de epidemias (variables = pares
`(t_i, t_j)` en cada arista) es exactamente el *factor graph dual* y se resuelve
con este mismo motor en **modo factor** (`examples/07_sir_desenredo.py`). La
generalización natural —añadir regiones de ciclo/plaqueta— se obtiene cambiando
solo la lista de `regions`.

Referencia central: Yedidia, Freeman, Weiss, *Constructing free-energy
approximations and generalized belief propagation algorithms*, IEEE Trans. Inf.
Theory 51(7), 2005.
