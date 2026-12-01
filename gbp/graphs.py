"""
gbp.graphs -- generadores de grafos sencillos (sin dependencias externas).

Todas las funciones devuelven aristas como tuplas (u, v) con u < v, para
variables enteras 0..n-1.
"""

import random


def path_edges(n):
    """Camino 0-1-2-...-(n-1)."""
    return [(i, i + 1) for i in range(n - 1)]


def cycle_edges(n):
    """Ciclo 0-1-...-(n-1)-0."""
    edges = [(i, i + 1) for i in range(n - 1)]
    if n > 2:
        edges.append((0, n - 1))
    return edges


def grid_edges(rows, cols):
    """Rejilla rows x cols con indices idx(i,j)=i*cols+j."""
    idx = lambda i, j: i * cols + j
    edges = []
    for i in range(rows):
        for j in range(cols):
            if j < cols - 1:
                edges.append((idx(i, j), idx(i, j + 1)))
            if i < rows - 1:
                edges.append((idx(i, j), idx(i + 1, j)))
    return edges


def grid_plaquettes(rows, cols):
    """Plaquetas (celdas 2x2) de una rejilla."""
    idx = lambda i, j: i * cols + j
    plaq = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            plaq.append((idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)))
    return plaq


def random_tree(n, seed=0):
    """Arbol aleatorio por union de cada nodo nuevo a uno ya conectado."""
    if n <= 1:
        return []
    rng = random.Random(seed)
    edges = []
    for v in range(1, n):
        u = rng.randrange(v)
        edges.append((min(u, v), max(u, v)))
    return edges


def erdos_renyi(n, p, seed=0, connected=False):
    """Grafo G(n,p); si `connected=True`, reintenta hasta que lo sea."""
    rng = random.Random(seed)
    while True:
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if rng.random() < p]
        if not connected or is_connected(n, edges):
            return edges


def is_connected(n, edges):
    adj = [[] for _ in range(n)]
    for (u, v) in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == n


def neighbors(n, edges):
    adj = [[] for _ in range(n)]
    for (u, v) in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj
