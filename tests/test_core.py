"""Pruebas del motor generico (gbp.core)."""

import math
import random
import unittest

from gbp import (Factor, RegionGraph, edge_regions, exact_logZ,
                 exact_marginals, model_from_spec, solve)


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def max_marg_error(rg, res):
    ex = exact_marginals(rg)
    return max(tv(res.marginal(v), ex[v]) for v in rg.variables)


def ising_factors(variables, edges, seed=0, scale=2.0):
    rng = random.Random(seed)
    factors = []
    for v in variables:
        h = rng.uniform(-scale, scale)
        factors.append(Factor(
            (v,), lambda x, h=h: math.exp(h * (2 * x[0] - 1))))
    for (i, j) in edges:
        J = rng.uniform(-scale, scale)
        factors.append(Factor(
            (i, j),
            lambda x, J=J: math.exp(J * (2 * x[0] - 1) * (2 * x[1] - 1))))
    return factors


class TestCore(unittest.TestCase):

    def test_arbol_con_unarios_exacto(self):
        n, q = 4, 2
        variables = tuple(range(n))
        domain = {v: q for v in variables}
        edges = list(zip(range(n - 1), range(1, n)))
        factors = ising_factors(variables, edges, seed=1, scale=1.0)

        rg = RegionGraph(variables, domain, factors)
        res = solve(rg, iters=5000, tol=1e-13)

        self.assertTrue(res.converged)
        self.assertLess(max_marg_error(rg, res), 1e-9)
        self.assertAlmostEqual(res.free_energy, -exact_logZ(rg), places=9)

    def test_region_unica_exacta(self):
        n, q = 4, 2
        variables = tuple(range(n))
        domain = {v: q for v in variables}
        edges = [(i, (i + 1) % n) for i in range(n)]
        factors = ising_factors(variables, edges, seed=3, scale=1.0)

        rg = RegionGraph(variables, domain, factors, [tuple(range(n))])
        res = solve(rg, tol=1e-13)

        self.assertEqual(rg.R, 1)
        self.assertLess(max_marg_error(rg, res), 1e-12)
        self.assertAlmostEqual(res.free_energy, -exact_logZ(rg), places=12)

    def test_junction_tree_exacto(self):
        n, q = 4, 2
        variables = tuple(range(n))
        domain = {v: q for v in variables}
        edges = [(i, (i + 1) % n) for i in range(n)]
        factors = ising_factors(variables, edges, seed=10)

        rg = RegionGraph(variables, domain, factors, [(0, 1, 2), (0, 2, 3)])
        res = solve(rg, tol=1e-13)

        self.assertTrue(res.converged)
        self.assertLess(max_marg_error(rg, res), 1e-9)
        self.assertAlmostEqual(res.free_energy, -exact_logZ(rg), places=9)

    def test_variables_no_ordenables(self):
        variables = ("a", "b", "c")
        domain = {"a": 2, "b": 2, "c": 2}
        factors = []
        for (u, v) in [("a", "b"), ("b", "c")]:
            factors.append(Factor(
                (u, v),
                lambda x, J=0.5: math.exp(J * (2 * x[0] - 1) * (2 * x[1] - 1))))

        rg = RegionGraph(variables, domain, factors)
        res = solve(rg, iters=5000, tol=1e-12)

        self.assertTrue(res.converged)
        self.assertLess(max_marg_error(rg, res), 1e-9)
        self.assertEqual(set(res.marginals()), set(variables))

    def test_ciclo_bethe_converge(self):
        n, q = 4, 2
        variables = tuple(range(n))
        domain = {v: q for v in variables}
        edges = [(i, (i + 1) % n) for i in range(n)]
        factors = ising_factors(variables, edges, seed=2)

        rg = RegionGraph(variables, domain, factors, edge_regions(edges))
        res = solve(rg, iters=10000, tol=1e-12)

        self.assertTrue(res.converged)
        self.assertLess(res.consistency, 1e-9)

    def test_regiones_invalidas(self):
        variables = (0, 1, 2)
        domain = {v: 2 for v in variables}
        f = Factor((0, 2), {(a, b): 1.0 for a in range(2) for b in range(2)})
        with self.assertRaises(ValueError):
            RegionGraph(variables, domain, [f], [(0, 1), (1, 2)])

    def test_limite_de_region(self):
        variables = (0, 1)
        domain = {v: 2 for v in variables}
        f = Factor((0, 1), {(a, b): 1.0 for a in range(2) for b in range(2)})
        rg = RegionGraph(variables, domain, [f])
        rg.MAX_REGION_STATES = 1
        with self.assertRaises(RuntimeError):
            solve(rg)

    def test_model_from_spec(self):
        spec = {
            "n": 3,
            "domain": 2,
            "factors": [
                {"scope": [0, 1],
                 "table": {"0,0": 1.0, "0,1": 0.5, "1,0": 0.5, "1,1": 1.0}},
                {"scope": [1, 2],
                 "table": {"0,0": 1.0, "0,1": 0.5, "1,0": 0.5, "1,1": 1.0}},
            ],
            "region_mode": "bethe",
        }
        rg = model_from_spec(spec)
        res = solve(rg, tol=1e-13)

        self.assertEqual(rg.mode, "factor")
        self.assertLess(max_marg_error(rg, res), 1e-9)

    def test_conteo_en_arbol(self):
        variables = (0, 1, 2)
        domain = {v: 2 for v in variables}
        factors = [
            Factor((0, 1), {(a, b): 1.0 for a in range(2) for b in range(2)}),
            Factor((1, 2), {(a, b): 1.0 for a in range(2) for b in range(2)}),
        ]
        rg = RegionGraph(variables, domain, factors)
        for v in variables:
            peso = sum(rg.c[r] for r in range(rg.R) if v in rg.regions[r])
            self.assertAlmostEqual(peso, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
