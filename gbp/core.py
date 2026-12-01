"""
gbp.core -- Generalized Belief Propagation (GBP) con Parent-to-Child (PTC)
==========================================================================

Motor didactico y generico de GBP sobre un *region graph*. La separacion de
responsabilidades es total:

    modelo     -> lista de `Factor` (potenciales como tabla o como funcion)
    regiones   -> opcional; clusters que definen el nivel de aproximacion
    algoritmo  -> RegionGraph + solve (factores, numeros de conteo, PTC)

Dos modos de construir el region graph (ver `RegionGraph`):

- mode="factor" (por defecto si no se dan regiones)
  Region graph de Bethe sobre el factor graph: una region por factor (con su
  factor asignado) y una por variable, con arcos factor -> variable. Maneja
  factores unarios y anidados. Es lo que hace exacto el "desenredo" (variables
  = pares (t_i,t_j) en aristas) cuando la red de contactos es un arbol.

- mode="cluster" (por defecto si se dan regiones)
  Las regiones dadas son clusters externos. Solo cuentan los maximales, se
  anaden sus intersecciones como separadores (clausura bajo interseccion) y
  cada factor se asigna al cluster externo mas pequeno que lo contiene. Sirve
  para aristas (Bethe), triangulos, plaquetas, ciclos, etc.

En ambos modos el potencial de region es el producto SOLO de los factores
asignados a ella, y los numeros de conteo de Moebius se calculan sobre los
ancestros del DAG de regiones (Yedidia, ec. 99):

    c_R = 1 - sum_{A ancestro de R} c_A

La aproximacion es EXACTA cuando el region graph es un arbol (p. ej. un unico
cluster que cubre todo, un junction tree, o el factor graph de un arbol). En
grafos con ciclos el region graph tiene ciclos y GBP es aproximado: esa es la
jerarquia Bethe -> aristas -> ciclos.

Convenciones
------------
- Variable: identificador *ordenable* (int o str).
- Dominio discreto: `domain[v] = q`, estados 0..q-1.
- `Factor(scope, potential)`: `potential` es dict {asignacion: valor} o una
  funcion `f(asignacion) -> valor`.

Referencia central: Yedidia, Freeman, Weiss, *Constructing free-energy
approximations and generalized belief propagation algorithms*, IEEE Trans. Inf.
Theory 51(7), 2005.
"""

import itertools
import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Utilidades basicas
# ---------------------------------------------------------------------------

def assignments(scope, domain):
    """Itera todas las asignaciones de `scope` respetando el dominio."""
    return itertools.product(*[range(domain[v]) for v in scope])


def restrict(assign, scope, sub):
    """Restringe `assign` (en el orden de `scope`) a las variables de `sub`."""
    if tuple(sub) == tuple(scope):
        return tuple(assign)
    pos = {v: i for i, v in enumerate(scope)}
    return tuple(assign[pos[v]] for v in sub)


def _dedupe(items):
    """Quita duplicados preservando el orden."""
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def _normalize(table):
    """Normaliza una tabla (dict asignacion -> valor) a una distribucion."""
    total = sum(table.values())
    if total <= 0.0:
        n = len(table)
        return {k: 1.0 / n for k in table}
    return {k: v / total for k, v in table.items()}


def _intersection_closure(outers, max_regions=20000, canon=None):
    """Clausura bajo interseccion no vacia de un conjunto de regiones."""
    if canon is None:
        canon = lambda vs: tuple(sorted(vs))
    regions = list(outers)
    seen = set(regions)
    frontier = list(outers)
    while frontier:
        nxt = []
        for a in frontier:
            sa = set(a)
            for b in outers:
                c = canon(sa & set(b))
                if c and c not in seen:
                    seen.add(c)
                    regions.append(c)
                    nxt.append(c)
                    if len(regions) > max_regions:
                        raise RuntimeError(
                            "demasiadas regiones al cerrar bajo interseccion; "
                            "reduce el numero/tamano de clusters"
                        )
        frontier = nxt
    return regions


# ---------------------------------------------------------------------------
# Factores
# ---------------------------------------------------------------------------

class Factor:
    """
    Un factor local.

    Parameters
    ----------
    scope : sequence
        Variables de las que depende el factor.
    potential : dict | callable
        - dict: mapea una tupla de estados (en el orden de `scope`) a un valor.
        - callable: recibe la tupla de estados y devuelve el valor.
    name : str, optional
        Etiqueta para depuracion.
    """

    def __init__(self, scope, potential, name=None):
        self.scope = tuple(scope)
        self.name = name
        self._fn = None
        self._table = None
        if callable(potential):
            self._fn = potential
        else:
            self._table = {tuple(k): float(v) for k, v in potential.items()}

    def value(self, assign):
        """Valor del factor sobre una asignacion de SU scope."""
        if self._fn is not None:
            return float(self._fn(tuple(assign)))
        return self._table[tuple(assign)]

    def __repr__(self):
        kind = "callable" if self._fn is not None else "table"
        return f"Factor(scope={self.scope}, {kind})"


# ---------------------------------------------------------------------------
# Region graph
# ---------------------------------------------------------------------------

class RegionGraph:
    """
    Region graph construido a partir de factores y, opcionalmente, clusters.

    Modos
    -----
    mode="factor" (por defecto si `regions` es None)
        Region graph de Bethe sobre el *factor graph*: una region por factor
        (con ese factor asignado) y una region por variable; arcos
        factor -> variable. Maneja factores unarios y anidados, y es exacto
        cuando el factor graph es un arbol (incluye el "desenredo").

    mode="cluster" (por defecto si se da `regions`)
        Las regiones dadas son clusters externos. Se usan solo los maximales,
        se anaden sus intersecciones como separadores y cada factor se asigna
        al cluster externo mas pequeno que lo contiene. Util para Kikuchi,
        plaquetas y ciclos.

    Parameters
    ----------
    variables : sequence
        Todas las variables del modelo.
    domain : dict[int|str, int]
        Tamano del dominio de cada variable.
    factors : list[Factor]
        Factores del modelo.
    regions : sequence[sequence] | None
        Clusters externos (solo en mode="cluster").
    add_intersections : bool
        En mode="cluster", anadir la clausura bajo interseccion.
    mode : "auto" | "factor" | "cluster"
    """

    #: Limite de estados por region para evitar explosiones de memoria.
    MAX_REGION_STATES = 2_000_000

    def __init__(self, variables, domain, factors, regions=None,
                 add_intersections=True, mode="auto"):
        # Se respeta el orden dado para admitir variables no comparables
        # (int, str, tuplas, ...). La canonicalizacion usa este orden.
        self.variables = tuple(variables)
        self._order = {v: i for i, v in enumerate(self.variables)}
        self.domain = {v: int(domain[v]) for v in self.variables}
        self.factors = list(factors)

        for v in self.variables:
            if self.domain[v] <= 0:
                raise ValueError(f"dominio invalido para la variable {v!r}")
        for f in self.factors:
            faltan = [v for v in f.scope if v not in self.domain]
            if faltan:
                raise ValueError(f"el factor {f!r} usa variables sin dominio: {faltan}")

        if mode == "auto":
            mode = "cluster" if regions is not None else "factor"
        if mode not in ("factor", "cluster"):
            raise ValueError(f"modo desconocido: {mode!r}")
        self.mode = mode

        if mode == "factor":
            self._build_factor_mode()
        else:
            self._build_cluster_mode(regions, add_intersections)

        self.edges = [(r, s) for r in range(self.R) for s in self.children[r]]
        self.c = self._counting_numbers()
        self._validate()
        self._rtab = {}

    # -- construccion -------------------------------------------------------
    def _canon(self, vs):
        """Tupla canonica de variables segun el orden global (sin sorted())."""
        return tuple(sorted(set(vs), key=self._order.__getitem__))

    def _build_factor_mode(self):
        self.regions = []
        self.rfacs = []
        self.factor_region_idx = []
        self.outer_regions = []
        self.nonmaximal_ignored = []

        # Una region por factor (con el factor asignado).
        for fi, f in enumerate(self.factors):
            reg = self._canon(f.scope)
            if not reg:
                raise ValueError("un factor no puede tener scope vacio")
            r = len(self.regions)
            self.regions.append(reg)
            self.rfacs.append([fi])
            self.factor_region_idx.append(r)
            self.outer_regions.append(reg)

        # Una region por variable (sin factor).
        var_index = {}
        for v in self.variables:
            var_index[v] = len(self.regions)
            self.regions.append((v,))
            self.rfacs.append([])

        self.R = len(self.regions)
        self.parents = [[] for _ in range(self.R)]
        self.children = [[] for _ in range(self.R)]
        # Arcos: region del factor -> regiones de sus variables.
        for fi, f in enumerate(self.factors):
            for v in self._canon(f.scope):
                s = var_index[v]
                self.children[fi].append(s)
                self.parents[s].append(fi)
        for r in range(self.R):
            self.children[r] = _dedupe(self.children[r])
            self.parents[r] = _dedupe(self.parents[r])

    def _build_cluster_mode(self, regions, add_intersections):
        if regions is None:
            raise ValueError("mode='cluster' requiere regions")
        raw = [self._canon(r) for r in regions]
        raw = _dedupe([r for r in raw if r])
        if not raw:
            raise ValueError("no hay regiones")
        for r in raw:
            for v in r:
                if v not in self.domain:
                    raise ValueError(f"la region {r} usa la variable desconocida {v!r}")

        # Solo cuentan las regiones maximales; las contenidas se ignoran.
        sets_raw = {r: set(r) for r in raw}
        outers = [r for r in raw if not any(sets_raw[r] < sets_raw[s] for s in raw if s != r)]
        self.nonmaximal_ignored = [r for r in raw if r not in outers]
        self.outer_regions = outers

        # Cada factor se asigna al cluster externo mas pequeno que lo contiene.
        outer_sets = [(r, set(r)) for r in outers]
        factor_region = []
        for f in self.factors:
            fs = set(f.scope)
            cand = [(len(r), r) for (r, s) in outer_sets if fs <= s]
            if not cand:
                raise ValueError(
                    f"el factor {f!r} no esta contenido en ninguna region externa; "
                    f"anade un cluster que incluya {f.scope}."
                )
            factor_region.append(min(cand)[1])

        region_list = list(outers)
        if add_intersections:
            region_list = _intersection_closure(outers, max_regions=20000,
                                               canon=self._canon)
        self.regions = _dedupe([self._canon(r) for r in region_list])
        self.R = len(self.regions)
        index = {r: i for i, r in enumerate(self.regions)}
        self.factor_region_idx = [index[r] for r in factor_region]

        self.rfacs = [[] for _ in range(self.R)]
        for fi, ri in enumerate(self.factor_region_idx):
            self.rfacs[ri].append(fi)

        # Arcos de cobertura por inclusion de conjuntos de variables.
        sets = [set(r) for r in self.regions]
        self.children = [[] for _ in range(self.R)]
        self.parents = [[] for _ in range(self.R)]
        for r in range(self.R):
            for s in range(self.R):
                if r != s and sets[s] < sets[r]:
                    intermedio = any(
                        sets[s] < sets[t] < sets[r]
                        for t in range(self.R) if t not in (r, s)
                    )
                    if not intermedio:
                        self.children[r].append(s)
                        self.parents[s].append(r)

    # -- numeros de conteo y validacion ------------------------------------
    def _ancestors(self):
        """Ancestros de cada region en el DAG (via caminos de arcos)."""
        anc = [set() for _ in range(self.R)]
        for r in range(self.R):
            stack = list(self.parents[r])
            seen = set()
            while stack:
                a = stack.pop()
                if a in seen:
                    continue
                seen.add(a)
                stack.extend(self.parents[a])
            anc[r] = seen
        return anc

    def _counting_numbers(self):
        """c_R = 1 - sum_{A ancestro de R} c_A (Yedidia, ec. 99)."""
        anc = self._ancestors()
        c = [0.0] * self.R
        for r in sorted(range(self.R), key=lambda r: len(anc[r])):
            c[r] = 1.0 - sum(c[a] for a in anc[r])
        return c

    def _validate(self):
        """Comprueba las condiciones de validez del region graph."""
        sets = [set(r) for r in self.regions]

        for v in self.variables:
            total = sum(self.c[r] for r in range(self.R) if v in sets[r])
            if abs(total - 1.0) > 1e-9:
                raise ValueError(
                    f"region graph invalido: la variable {v!r} aparece con peso "
                    f"{total:.3f} (deberia ser 1). Revisa las regiones."
                )

        for f, ri in zip(self.factors, self.factor_region_idx):
            if abs(self.c[ri] - 1.0) > 1e-9:
                raise ValueError(
                    f"region graph invalido: el factor {f!r} esta asignado a la "
                    f"region {self.regions[ri]} con numero de conteo "
                    f"{self.c[ri]:.3f} (deberia ser 1)."
                )

    # -- potenciales de region ---------------------------------------------
    def region_factors(self, r):
        """Factores asignados a la region r."""
        return [self.factors[fi] for fi in self.rfacs[r]]

    def region_table(self, r):
        """Tabla e^{-E_r}(x_r) = producto de los factores asignados a r."""
        if r in self._rtab:
            return self._rtab[r]
        scope = self.regions[r]
        size = self.region_size(r)
        if size > self.MAX_REGION_STATES:
            raise RuntimeError(
                f"la region {scope} tiene {size} estados (> MAX_REGION_STATES="
                f"{self.MAX_REGION_STATES}); usa regiones mas pequenas o sube "
                f"el limite conscientemente"
            )
        pos = {v: i for i, v in enumerate(scope)}
        finfo = [(self.factors[fi], tuple(pos[v] for v in self.factors[fi].scope))
                 for fi in self.rfacs[r]]
        table = {}
        for a in assignments(scope, self.domain):
            val = 1.0
            for f, idx in finfo:
                val *= f.value(tuple(a[i] for i in idx))
            table[a] = val
        self._rtab[r] = table
        return table

    def region_size(self, r):
        """Numero de estados de la region (coste de su tabla)."""
        n = 1
        for v in self.regions[r]:
            n *= self.domain[v]
        return n

    # -- utilidades ---------------------------------------------------------
    def region_containing(self, var, smallest=True):
        """Indice de una region que contiene `var` (por defecto la mas pequena)."""
        cand = [r for r in range(self.R) if var in self.regions[r]]
        if not cand:
            raise ValueError(f"ninguna region contiene la variable {var!r}")
        key = (lambda r: len(self.regions[r])) if smallest else (lambda r: -len(self.regions[r]))
        return min(cand, key=key)

    def __repr__(self):
        return f"RegionGraph(R={self.R}, outer={self.outer_regions})"


# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------

@dataclass
class GBPResult:
    region_beliefs: dict            # r -> {asignacion: prob}
    messages: dict                  # (r,s) -> {asignacion de s: valor}
    free_energy: float              # F_Kikuchi ~ -ln Z
    consistency: float              # max |margen(b_r) - b_s| sobre aristas
    iterations: int
    converged: bool
    residual: float
    _rg: RegionGraph = field(repr=False)

    def log_partition(self):
        """Estimacion de ln Z (=-F)."""
        return -self.free_energy

    def marginal(self, var):
        """Marginal de una variable, tomada de la region mas pequena que la contiene."""
        rg = self._rg
        r = rg.region_containing(var)
        scope = rg.regions[r]
        pos = scope.index(var)
        out = [0.0] * rg.domain[var]
        for a, p in self.region_beliefs[r].items():
            out[a[pos]] += p
        s = sum(out)
        return [x / s for x in out] if s > 0 else [1.0 / len(out)] * len(out)

    def marginals(self):
        """Dict var -> distribucion marginal."""
        return {v: self.marginal(v) for v in self._rg.variables}


# ---------------------------------------------------------------------------
# Motor GBP / PTC
# ---------------------------------------------------------------------------

def solve(rg, iters=2000, tol=1e-11, damping=0.0, verbose=False):
    """
    Corre GBP con actualizacion Parent-to-Child sobre el region graph.

    Mensajes: se guardan sobre las variables de la region *hija* (la pequena).
    - padre -> hijo  m_{r->s}(x_s)
    - hijo -> padre  m_{s->r}(x_s)  (reconstruido via la creencia de s)

    Parameters
    ----------
    rg : RegionGraph
    iters : int
    tol : float
        Umbral de cambio maximo para declarar convergencia.
    damping : float in [0,1)
        Mezcla mensaje nuevo/viejo: nuevo = (1-damping)*nuevo + damping*viejo.
    verbose : bool
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError("damping debe estar en [0,1)")

    ren = {r: rg.region_table(r) for r in range(rg.R)}

    msg = {}
    for (r, s) in rg.edges:
        u = {a: 1.0 for a in assignments(rg.regions[s], rg.domain)}
        msg[(r, s)] = dict(u)
        msg[(s, r)] = dict(u)

    residual = float("inf")
    iterations = 0
    for it in range(iters):
        iterations = it + 1
        new = {}

        # (1) padre -> hijo
        for (r, s) in rg.edges:
            scope_r = rg.regions[r]
            sub = rg.regions[s]
            table = ren[r]
            out = {a: 0.0 for a in assignments(sub, rg.domain)}
            for xr, val in table.items():
                v = val
                for p in rg.parents[r]:
                    v *= msg[(p, r)][xr]
                for ch in rg.children[r]:
                    if ch != s:
                        v *= msg[(ch, r)][restrict(xr, scope_r, rg.regions[ch])]
                out[restrict(xr, scope_r, sub)] += v
            new[(r, s)] = _normalize(out)

        # (2) hijo -> padre (reconstruccion PTC: b_s / m_{r->s})
        for (r, s) in rg.edges:
            scope_s = rg.regions[s]
            table = ren[s]
            out = {}
            for xs, val in table.items():
                v = val
                for p in rg.parents[s]:
                    v *= msg[(p, s)][xs]
                for ch in rg.children[s]:
                    v *= msg[(ch, s)][restrict(xs, scope_s, rg.regions[ch])]
                v /= max(msg[(r, s)][xs], 1e-300)
                out[xs] = v
            new[(s, r)] = _normalize(out)

        residual = max(
            (abs(new[k][a] - msg[k][a]) for k in new for a in new[k]),
            default=0.0,
        )

        if damping > 0.0:
            for k, nk in new.items():
                old = msg[k]
                msg[k] = {a: (1.0 - damping) * nk[a] + damping * old[a] for a in nk}
        else:
            msg = new

        if verbose and (it % 10 == 0 or residual < tol):
            print(f"  iter {it:4d}  residual = {residual:.3e}")
        if residual < tol:
            break

    beliefs = _beliefs(rg, msg, ren)
    cons = _consistency(rg, beliefs)
    F = _kikuchi_free_energy(rg, beliefs, ren)

    return GBPResult(
        region_beliefs=beliefs,
        messages=msg,
        free_energy=F,
        consistency=cons,
        iterations=iterations,
        converged=(residual < tol),
        residual=residual,
        _rg=rg,
    )


def _beliefs(rg, msg, ren):
    b = {}
    for r in range(rg.R):
        scope = rg.regions[r]
        acc = {}
        for xr, val in ren[r].items():
            v = val
            for p in rg.parents[r]:
                v *= msg[(p, r)][xr]
            for ch in rg.children[r]:
                v *= msg[(ch, r)][restrict(xr, scope, rg.regions[ch])]
            acc[xr] = v
        b[r] = _normalize(acc)
    return b


def _consistency(rg, beliefs):
    worst = 0.0
    for (r, s) in rg.edges:
        vr, vs = rg.regions[r], rg.regions[s]
        marg = {a: 0.0 for a in assignments(vs, rg.domain)}
        for xr, val in beliefs[r].items():
            marg[restrict(xr, vr, vs)] += val
        for a in marg:
            worst = max(worst, abs(marg[a] - beliefs[s][a]))
    return worst


def _kikuchi_free_energy(rg, beliefs, ren):
    """F_Kikuchi = sum_R c_R [ <E_R> + H(b_R) ], estimacion de -ln Z."""
    F = 0.0
    for r in range(rg.R):
        U = 0.0
        H = 0.0
        for xr, psi in ren[r].items():
            br = beliefs[r][xr]
            if br <= 0.0:
                continue
            if psi > 0.0:
                U += br * (-math.log(psi))
            H += br * math.log(br)
        F += rg.c[r] * (U + H)
    return F


# ---------------------------------------------------------------------------
# Constructores de regiones
# ---------------------------------------------------------------------------

def bethe_regions(factors, variables=None):
    """Regiones de Bethe: los soportes de los factores (externas).

    Las variables compartidas se anaden solas como intersecciones. El orden de
    las variables se normaliza dentro de RegionGraph.
    """
    return _dedupe([tuple(f.scope) for f in factors])


def edge_regions(edges):
    """Regiones externas = aristas. Sus intersecciones son los vertices."""
    return _dedupe([tuple(e) for e in edges])


def add_cluster(regions, cluster):
    """Anade un cluster mayor (sera el unico maximal si contiene a los demas)."""
    return _dedupe([tuple(r) for r in regions] + [tuple(cluster)])


# ---------------------------------------------------------------------------
# Verificacion exacta (solo para grafos pequenos)
# ---------------------------------------------------------------------------

def exact_logZ(rg):
    """ln Z por enumeracion directa sobre todas las variables."""
    Z = 0.0
    pos = {v: i for i, v in enumerate(rg.variables)}
    for a in assignments(rg.variables, rg.domain):
        val = 1.0
        for f in rg.factors:
            val *= f.value(tuple(a[pos[v]] for v in f.scope))
        Z += val
    return math.log(Z) if Z > 0 else float("-inf")


def exact_marginals(rg):
    """Marginales exactas por enumeracion directa."""
    Z = 0.0
    acc = {v: [0.0] * rg.domain[v] for v in rg.variables}
    pos = {v: i for i, v in enumerate(rg.variables)}
    for a in assignments(rg.variables, rg.domain):
        val = 1.0
        for f in rg.factors:
            val *= f.value(tuple(a[pos[v]] for v in f.scope))
        if val == 0.0:
            continue
        Z += val
        for v in rg.variables:
            acc[v][a[pos[v]]] += val
    if Z > 0:
        for v in rg.variables:
            acc[v] = [x / Z for x in acc[v]]
    return acc


# ---------------------------------------------------------------------------
# Carga de modelos desde un "input" (dict o JSON)
# ---------------------------------------------------------------------------

def _parse_key(key):
    """Convierte una clave de tabla en una tupla de enteros.

    Acepta tuplas/listas ya hechas o cadenas tipo "0,1" / "0 1".
    """
    if isinstance(key, (tuple, list)):
        return tuple(int(x) for x in key)
    if isinstance(key, str):
        partes = key.replace(",", " ").split()
        return tuple(int(x) for x in partes)
    return (int(key),)


def model_from_spec(spec):
    """Construye un RegionGraph desde una especificacion (dict estilo JSON).

    Formato::

        {
          "variables": [0, 1, 2, 3],        # o bien  "n": 4
          "domain": 2,                       # int o {var: q}
          "factors": [
            {"scope": [0, 1], "table": {"0,0": 1.0, "0,1": 0.6, ...}},
            {"scope": [2],    "table": {"0": 0.8, "1": 1.2}},
            # en Python tambien: {"scope": [0,1], "potential": lambda x: ...}
          ],
          "regions": [[0,1],[1,2], ...],     # opcional (clusters externos)
          "region_mode": "bethe" | "edges"   # solo si no hay "regions"
        }
    """
    if "variables" in spec:
        variables = tuple(spec["variables"])
    else:
        variables = tuple(range(int(spec["n"])))

    dom = spec.get("domain", 2)
    if isinstance(dom, int):
        domain = {v: dom for v in variables}
    else:
        domain = {v: int(dom[str(v)] if str(v) in dom else dom[v]) for v in variables}

    factors = []
    for fd in spec["factors"]:
        scope = tuple(fd["scope"])
        if "potential" in fd and callable(fd["potential"]):
            pot = fd["potential"]
        else:
            pot = {_parse_key(k): float(val) for k, val in fd["table"].items()}
        factors.append(Factor(scope, pot, name=fd.get("name")))

    regions = spec.get("regions")
    if regions is None:
        mode = spec.get("region_mode", "bethe")
        if mode == "bethe":
            # modo factor: una region por factor + una por variable
            regions = None
        elif mode == "edges":
            if "edges" not in spec:
                raise ValueError("region_mode='edges' requiere la clave 'edges'")
            regions = edge_regions(spec["edges"])
        else:
            raise ValueError(f"region_mode desconocido: {mode!r}")

    return RegionGraph(variables, domain, factors, regions)


def model_from_json(path):
    """Carga una especificacion desde un fichero JSON y devuelve el RegionGraph."""
    import json
    with open(path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    return model_from_spec(spec)
