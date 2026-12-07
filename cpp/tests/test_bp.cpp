#include "sir.hpp"
#include "sir_bp.hpp"

using namespace sir;

static int g_fails = 0;

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            cerr << "FAIL: " << msg << "  (" << __FILE__ << ":" << __LINE__ \
                 << ")\n";                                                   \
            ++g_fails;                                                       \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                           \
    do {                                                                     \
        ld _a = (a), _b = (b);                                               \
        if (fabsl(_a - _b) > (tol)) {                                        \
            cerr << "FAIL: " << msg << "  got " << (double)_a << " expected " \
                 << (double)_b << "  (" << __FILE__ << ":" << __LINE__       \
                 << ")\n";                                                   \
            ++g_fails;                                                       \
        }                                                                    \
    } while (0)

static ld maxdiff_Pt(const Posterior& ex, const BPResult& r, int n, int T) {
    ld d = 0.0L;
    for (int i = 0; i < n; ++i)
        for (ll tau = 0; tau <= T + 1; ++tau)
            d = max(d, fabsl(ex.P_t[i][tau] - r.P_t[i][tau]));
    return d;
}

static void compare_full(const Posterior& ex, const BPResult& r, int n, int T,
                         ld tol, const string& tag) {
    for (int i = 0; i < n; ++i) {
        CHECK_NEAR(r.P_seed[i], ex.P_seed[i], tol, tag + ": P_seed");
        CHECK_NEAR(r.P_S[i], ex.P_S[i], tol, tag + ": P_S");
        CHECK_NEAR(r.P_I[i], ex.P_I[i], tol, tag + ": P_I");
        CHECK_NEAR(r.P_R[i], ex.P_R[i], tol, tag + ": P_R");
        for (ll tau = 0; tau <= T + 1; ++tau)
            CHECK_NEAR(r.P_t[i][tau], ex.P_t[i][tau], tol, tag + ": P_t");
    }
}

static void test_bp_tree_exact() {
    Params p;
    p.T = 3;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;
    Graph G = Graph::path(3);
    Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN}};

    Posterior ex = exact_posterior(G, p, obs);
    BPParams bpp;
    bpp.max_iters = 5000;
    bpp.tol = 1e-12L;
    bpp.damping = 0.3L;
    bpp.compute_free_energy = true;
    bpp.fe_max_degree = 2;
    BPResult r = bp(G, p, obs, bpp);

    CHECK(r.converged, "BP deberia converger en un arbol");
    CHECK(r.fe_computed, "la energia libre deberia calcularse");
    CHECK_NEAR(r.logZ, ex.logZ, 1e-6L, "logZ Bethe vs exacto en arbol");
    compare_full(ex, r, G.n, p.T, 1e-6L, "arbol");
}

static void test_bp_conditioned_tree() {
    Params p;
    p.T = 4;
    p.lambda = 0.6L;
    p.mu = 0.5L;
    p.gamma = 0.15L;
    Graph G = Graph::path(4);
    mt19937_64 rng(99);
    Trajectory tr = simulate(G, p, rng);

    Observation obs;
    obs.state.assign(G.n, UNKNOWN);
    for (int i = 0; i < G.n; ++i) obs.state[i] = (int)tr.stateT[i];

    Posterior ex = exact_posterior(G, p, obs);
    BPParams bpp;
    bpp.max_iters = 5000;
    bpp.tol = 1e-12L;
    bpp.damping = 0.3L;
    BPResult r = bp(G, p, obs, bpp);

    CHECK(r.converged, "BP condicionado deberia converger en un arbol");
    compare_full(ex, r, G.n, p.T, 1e-6L, "arbol condicionado");
}

static void test_bp_cycle_approximate() {
    Params p;
    p.T = 3;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;
    Graph G = Graph::cycle(4);
    Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}};

    Posterior ex = exact_posterior(G, p, obs);
    BPParams bpp;
    bpp.max_iters = 5000;
    bpp.tol = 1e-12L;
    bpp.damping = 0.5L;
    bpp.compute_free_energy = true;
    bpp.fe_max_degree = 2;
    BPResult r = bp(G, p, obs, bpp);

    ld d = maxdiff_Pt(ex, r, G.n, p.T);
    ld dF = fabsl(r.logZ - ex.logZ);
    cout << "  ciclo4: converged=" << r.converged << " iters=" << r.iters
         << " residual=" << (double)r.residual
         << " max|P_t^BP - P_t^exacta|=" << (double)d
         << " |logZ_BP - logZ_ex|=" << (double)dF << "\n";
    // En un ciclo BP es aproximado, pero debe quedar cerca de la exacta.
    CHECK(d < 0.15L, "BP en ciclo4 deberia estar razonablemente cerca");
    CHECK(dF < 0.3L, "logZ de Bethe en ciclo4 deberia estar cerca");
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    test_bp_tree_exact();
    test_bp_conditioned_tree();
    test_bp_cycle_approximate();

    if (g_fails == 0) {
        cout << "OK: tests de BP pasaron\n";
        return 0;
    }
    cerr << g_fails << " test(s) de BP fallaron\n";
    return 1;
}
