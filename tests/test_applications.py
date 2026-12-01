"""Pruebas de las aplicaciones Ising y SIR."""

import unittest

from gbp import exact_marginals
from gbp.applications import ising, sir
from gbp.graphs import grid_edges, random_tree


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def max_marg_error(rg, res):
    ex = exact_marginals(rg)
    return max(tv(res.marginal(v), ex[v]) for v in rg.variables)


class TestIsing(unittest.TestCase):

    def test_arbol_exacto(self):
        n = 6
        rg, res = ising.run_ising(
            n, random_tree(n, seed=1), fields=0.3, iters=5000, tol=1e-12)
        self.assertTrue(res.converged)
        self.assertLess(max_marg_error(rg, res), 1e-9)

    def test_rejilla_converge(self):
        rg, res = ising.run_ising(
            9, grid_edges(3, 3), fields=0.2, iters=10000, tol=1e-12)
        self.assertTrue(res.converged)
        self.assertLess(res.consistency, 1e-9)


class TestSIR(unittest.TestCase):

    def test_desenredo_exacto_en_arbol(self):
        n, tmax = 5, 3
        edges = sir.path(n)
        rg_d, res_d, edges_d, inc = sir.run_dual(
            n, edges, tmax=tmax, iters=5000, tol=1e-12)
        ex = sir.exact_marginals(n, edges, tmax=tmax)

        self.assertTrue(res_d.converged)
        for i in range(n):
            self.assertLess(
                tv(sir.dual_node_marginal(res_d, i, inc, tmax), ex[i]), 1e-9)

    def test_ingenuo_no_exacto_en_arbol(self):
        n, tmax = 5, 3
        edges = sir.path(n)
        rg_n, res_n = sir.run_naive(
            n, edges, tmax=tmax, iters=5000, tol=1e-12)
        ex = sir.exact_marginals(n, edges, tmax=tmax)
        marg = res_n.marginals()
        err = sum(tv(marg[i], ex[i]) for i in range(n)) / n
        self.assertGreater(err, 1e-3)


if __name__ == "__main__":
    unittest.main()
