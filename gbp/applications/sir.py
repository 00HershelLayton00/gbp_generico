"""
gbp.applications.sir -- SIR por tiempos de activacion y truco de desenredo.

Modelo (Altarelli et al.): cada nodo tiene un tiempo de activacion t_i en
{0,1,...,T, INF}. t_i=0 con probabilidad gamma (semilla); si no,
t_i = 1 + min_{j vecino} t_j (contagio deterministico) con probabilidad 1-gamma.

Dos factor graphs:

- `build_naive`: variables t_i, un factor psi_i por nodo sobre (t_i, vecinos).
  Como dos nodos vecinos comparten el par (t_i,t_j), el factor graph tiene
  ciclos 4 aunque la red de contactos sea un arbol -> Bethe NO es exacto.

- `build_dual` (desenredo): variables por arista y_e = (t_u, t_v); un factor por
  nodo sobre sus aristas incidentes. Este factor graph "espeja" la red, y si la
  red es un arbol el factor graph dual es un arbol -> Bethe EXACTO.

Uso::

    from gbp.applications import sir
    rg, res, edges, inc = sir.run_dual(5, sir.path(5))
    print(sir.dual_node_marginal(res, 0, inc))
"""

import itertools

from ..core import Factor, RegionGraph, solve

GAMMA = 0.3
TMAX = 3


def _params(tmax):
    inf = tmax + 1
    q = tmax + 2

    def nxt(x):
        return x + 1 if x < inf else inf

    return q, inf, nxt


def psi(ti, nbr_times, gamma, tmax):
    """Potencial local de un nodo dadas las tiempos de sus vecinos."""
    q, inf, nxt = _params(tmax)
    if ti == 0:
        return gamma
    if not nbr_times:
        return 0.0
    m = min(nbr_times)
    return (1.0 - gamma) if ti == nxt(m) else 0.0


def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def cycle(n):
    edges = path(n)
    if n > 2:
        edges.append((0, n - 1))
    return edges


def _norm_edges(edges):
    out = []
    seen = set()
    for (u, v) in edges:
        e = (u, v) if u < v else (v, u)
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


def _neighbors(n, edges):
    adj = [[] for _ in range(n)]
    for (u, v) in edges:
        adj[u].append(v)
        adj[v].append(u)
    return [sorted(a) for a in adj]


# ---------------------------------------------------------------------------
# Factor graph "ingenuo" (variables = tiempos t_i)
# ---------------------------------------------------------------------------

def build_naive(n, edges, gamma=GAMMA, tmax=TMAX):
    q, inf, _ = _params(tmax)
    variables = tuple(range(n))
    domain = {v: q for v in variables}
    nbrs = _neighbors(n, edges)
    factors = []
    for i in range(n):
        scope = (i,) + tuple(nbrs[i])

        def pot(x, gamma=gamma, tmax=tmax):
            return psi(x[0], list(x[1:]), gamma, tmax)

        factors.append(Factor(scope, pot, name=f"psi{i}"))
    return variables, domain, factors


# ---------------------------------------------------------------------------
# Factor graph dual (desenredo; variables = pares por arista)
# ---------------------------------------------------------------------------

def _dual_info(n, edges):
    """Devuelve (edge_id, incidente) donde incidente[i] = [(e, ifirst), ...]."""
    edge_id = {e: k for k, e in enumerate(edges)}
    inc = [[] for _ in range(n)]
    for (u, v) in edges:
        e = edge_id[(u, v)]
        inc[u].append((e, True))    # u es la primera componente de (t_u,t_v)
        inc[v].append((e, False))   # v es la segunda
    return edge_id, inc


def build_dual(n, edges, gamma=GAMMA, tmax=TMAX):
    edges = _norm_edges(edges)
    q, inf, _ = _params(tmax)
    edge_id, inc = _dual_info(n, edges)
    for i in range(n):
        if not inc[i]:
            raise ValueError(
                f"el nodo {i} esta aislado: el desenredo necesita red conexa")

    variables = tuple(range(len(edges)))
    domain = {e: q * q for e in variables}
    decode = lambda y: (y // q, y % q)

    factors = []
    for i in range(n):
        scope = tuple(e for (e, _) in inc[i])
        orient = tuple(ifirst for (_, ifirst) in inc[i])

        def pot(x, i=i, orient=orient, gamma=gamma, tmax=tmax):
            tis, nbrs = [], []
            for k, ifirst in enumerate(orient):
                a, b = decode(x[k])
                if ifirst:
                    tis.append(a)
                    nbrs.append(b)
                else:
                    tis.append(b)
                    nbrs.append(a)
            if len(set(tis)) > 1:      # consistencia de t_i entre aristas
                return 0.0
            return psi(tis[0], nbrs, gamma, tmax)

        factors.append(Factor(scope, pot, name=f"nodo{i}"))
    return variables, domain, factors, edges, inc


# ---------------------------------------------------------------------------
# Resolucion
# ---------------------------------------------------------------------------

def run_naive(n, edges, gamma=GAMMA, tmax=TMAX, **solve_kwargs):
    variables, domain, factors = build_naive(n, edges, gamma, tmax)
    rg = RegionGraph(variables, domain, factors)
    return rg, solve(rg, **solve_kwargs)


def run_dual(n, edges, gamma=GAMMA, tmax=TMAX, **solve_kwargs):
    variables, domain, factors, edges, inc = build_dual(n, edges, gamma, tmax)
    rg = RegionGraph(variables, domain, factors)
    return rg, solve(rg, **solve_kwargs), edges, inc


def dual_node_marginal(res, i, inc, tmax=TMAX):
    """P(t_i) a partir de la marginal dual de una arista incidente a i."""
    q, inf, _ = _params(tmax)
    e, ifirst = inc[i][0]
    m = res.marginal(e)                 # distribucion sobre (t_u, t_v)
    out = [0.0] * q
    for y, p in enumerate(m):
        a, b = y // q, y % q
        out[a if ifirst else b] += p
    s = sum(out)
    return [x / s for x in out] if s > 0 else [1.0 / q] * q


def exact_marginals(n, edges, gamma=GAMMA, tmax=TMAX):
    """P(t_i) exacta por enumeracion sobre t_0..t_{n-1} (n pequeno)."""
    q, inf, _ = _params(tmax)
    nbrs = _neighbors(n, edges)
    Z = 0.0
    acc = [[0.0] * q for _ in range(n)]
    for t in itertools.product(range(q), repeat=n):
        val = 1.0
        for i in range(n):
            val *= psi(t[i], [t[j] for j in nbrs[i]], gamma, tmax)
            if val == 0.0:
                break
        if val == 0.0:
            continue
        Z += val
        for i in range(n):
            acc[i][t[i]] += val
    if Z <= 0:
        raise ValueError("Z=0: revisa gamma/tmax")
    return [[x / Z for x in a] for a in acc]


def _tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def _marg_naive(res):
    return res.marginals()


def _marg_dual(res, n, inc, tmax=TMAX):
    return {i: dual_node_marginal(res, i, inc, tmax) for i in range(n)}


def _report(nombre, n, marg, ex, res):
    err = sum(_tv(marg[i], ex[i]) for i in range(n)) / n
    print(f"  {nombre:<12} converged={str(res.converged):<5} "
          f"consist={res.consistency:.1e}  TV media(t_i)={err:.2e}")
    return err


def main():
    print("=== Aplicacion 2: SIR y desenredo ===")
    n, tmax = 5, 3

    print(f"\nRed = camino de {n} nodos (es un arbol):")
    edges = path(n)
    rg_n, res_n = run_naive(n, edges, tmax=tmax, iters=5000, tol=1e-12)
    rg_d, res_d, edges_d, inc = run_dual(n, edges, tmax=tmax, iters=5000, tol=1e-12)
    ex = exact_marginals(n, edges, tmax=tmax)
    _report("ingenuo", n, _marg_naive(res_n), ex, res_n)
    _report("desenredo", n, _marg_dual(res_d, n, inc, tmax), ex, res_d)

    print("\nRed = ciclo de 4 nodos (ambos aproximados):")
    edges = cycle(4)
    rg_n, res_n = run_naive(4, edges, tmax=tmax, iters=5000, tol=1e-12)
    rg_d, res_d, edges_d, inc = run_dual(4, edges, tmax=tmax, iters=5000, tol=1e-12)
    ex = exact_marginals(4, edges, tmax=tmax)
    _report("ingenuo", 4, _marg_naive(res_n), ex, res_n)
    _report("desenredo", 4, _marg_dual(res_d, 4, inc, tmax), ex, res_d)

    print("\nLeccion: en arbol el desenredo (Bethe dual) es exacto y el factor")
    print("graph ingenuo no; en ciclos ambos son aproximados.")


if __name__ == "__main__":
    main()
