#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp.hpp"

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

static ld maxdiff_t(const vector<vld>& a, const vector<vld>& b, int n, int T) {
    ld d = 0.0L;
    for (int i = 0; i < n; ++i)
        for (ll tau = 0; tau <= T + 1; ++tau)
            d = max(d, fabsl(a[i][tau] - b[i][tau]));
    return d;
}

static ld maxdiff_v(const vld& a, const vld& b) {
    ld d = 0.0L;
    for (size_t i = 0; i < a.size(); ++i) d = max(d, fabsl(a[i] - b[i]));
    return d;
}

static void run_case(const Graph& G, const Params& p, const Observation& obs,
                     const string& name, bool is_tree) {
    Posterior ex = exact_posterior(G, p, obs);

    BPParams ap;
    ap.max_iters = 4000;
    ap.tol = 1e-10L;
    ap.damping = 0.3L;
    BPResult A = bp(G, p, obs, ap);

    GBPParams gp;
    gp.max_iters = 4000;
    gp.tol = 1e-10L;
    gp.damping = 0.3L;
    GBPResult B = gbp(G, p, obs, gp);

    ld dAB = maxdiff_t(A.P_t, B.P_t, G.n, p.T);
    ld dAE = maxdiff_t(A.P_t, ex.P_t, G.n, p.T);
    ld dBE = maxdiff_t(B.P_t, ex.P_t, G.n, p.T);
    ld sAB = maxdiff_v(A.P_seed, B.P_seed);
    ld sAE = maxdiff_v(A.P_seed, ex.P_seed);
    ld sBE = maxdiff_v(B.P_seed, ex.P_seed);

    cout << "=== " << name << " ===\n";
    cout << "  A(BP articulo): conv=" << A.converged << " it=" << A.iters
         << " res=" << (double)A.residual << "\n";
    cout << "  B(GBP/PTC)    : conv=" << B.converged << " it=" << B.iters
         << " res=" << (double)B.residual << "\n";
    cout << "  max|P_t A-B|=" << (double)dAB
         << "  max|P_t A-ex|=" << (double)dAE
         << "  max|P_t B-ex|=" << (double)dBE << "\n";
    cout << "  max|Pseed A-B|=" << (double)sAB
         << "  A-ex=" << (double)sAE << "  B-ex=" << (double)sBE << "\n\n";

    CHECK(A.converged, name + ": A debe converger");
    CHECK(B.converged, name + ": B debe converger");
    CHECK(dAB < 1e-6L, name + ": A y B deben coincidir (R1)");
    CHECK(sAB < 1e-6L, name + ": P_seed A y B deben coincidir (R1)");
    if (is_tree) {
        CHECK(dAE < 1e-6L, name + ": A debe ser exacta en arbol");
        CHECK(dBE < 1e-6L, name + ": B debe ser exacta en arbol");
    } else {
        CHECK(dAE < 0.30L, name + ": A cerca de la exacta en ciclo");
        CHECK(dBE < 0.30L, name + ": B cerca de la exacta en ciclo");
    }
}

static Observation sim_observation(const Graph& G, const Params& p, uint64_t seed,
                                   int min_nons) {
    mt19937_64 rng(seed);
    for (int attempt = 0; attempt < 20000; ++attempt) {
        Trajectory tr = simulate(G, p, rng);
        int nonS = 0;
        for (int i = 0; i < G.n; ++i) nonS += (tr.stateT[i] != S);
        if (nonS >= min_nons) {
            Observation obs;
            obs.state.assign(G.n, UNKNOWN);
            for (int i = 0; i < G.n; ++i) obs.state[i] = (int)tr.stateT[i];
            return obs;
        }
    }
    Observation obs;
    obs.state.assign(G.n, UNKNOWN);
    return obs;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Params p;
    p.T = 3;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;

    // Arbol sin observar
    {
        Graph G = Graph::path(3);
        Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN}};
        run_case(G, p, obs, "camino 3, sin observar", true);
    }
    // Arbol condicionado
    {
        Graph G = Graph::path(4);
        Observation obs = sim_observation(G, p, 123, 2);
        run_case(G, p, obs, "camino 4, condicionado", true);
    }
    // Ciclo sin observar
    {
        Graph G = Graph::cycle(4);
        Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}};
        run_case(G, p, obs, "ciclo 4, sin observar", false);
    }
    // Ciclo condicionado
    {
        Graph G = Graph::cycle(4);
        Observation obs = sim_observation(G, p, 321, 2);
        run_case(G, p, obs, "ciclo 4, condicionado", false);
    }

    if (g_fails == 0) {
        cout << "OK: BP(articulo) y GBP/PTC coinciden en R1 y validan vs exacta\n";
        return 0;
    }
    cerr << g_fails << " test(s) fallaron\n";
    return 1;
}
