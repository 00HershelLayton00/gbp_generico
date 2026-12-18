#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp.hpp"
#include "sir_gbp_real.hpp"
#include "sir_gbp_real_optimizado.hpp"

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

static Observation sim_observation(const Graph& G, const Params& p,
                                   uint64_t seed, int min_nons) {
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

static void run_case(const Graph& G, const Params& p, const Observation& obs,
                     const string& name, bool is_tree) {
    Posterior ex = exact_posterior(G, p, obs);

    BPParams ap;
    ap.max_iters = 6000;
    ap.tol = 1e-11L;
    ap.damping = 0.3L;
    BPResult A = bp(G, p, obs, ap);

    GBPRealParams gr;
    gr.max_iters = 6000;
    gr.tol = 1e-11L;
    gr.damping = 0.3L;
    gr.check_support = true;
    GBPRealResult R = gbp_real(G, p, obs, gr);

    GBPRealOptParams go;
    go.max_iters = 6000;
    go.tol = 1e-11L;
    go.damping = 0.3L;
    go.check_support = true;
    GBPRealOptResult O = gbp_real_optimizado(G, p, obs, go);

    const ld dAO = maxdiff_t(A.P_t, O.P_t, G.n, p.T);
    const ld sAO = maxdiff_v(A.P_seed, O.P_seed);
    const ld dRO = maxdiff_t(R.P_t, O.P_t, G.n, p.T);
    const ld eO = maxdiff_t(O.P_t, ex.P_t, G.n, p.T);

    cout << "=== " << name << " ===\n";
    cout << "  GBPopt: conv=" << O.converged << " it=" << O.iters
         << " res=" << (double)O.residual << "\n";
    cout << "  BP-vs-opt max|P_t|=" << (double)dAO
         << "  max|Pseed|=" << (double)sAO << "\n";
    cout << "  real-vs-opt max|P_t|=" << (double)dRO << "\n";
    cout << "  exact-vs-opt max|P_t|=" << (double)eO << "\n\n";

    CHECK(O.converged, name + ": GBPopt debe converger");
    CHECK(dAO < 1e-6L, name + ": GBPopt y BP deben coincidir");
    CHECK(sAO < 1e-6L, name + ": P_seed GBPopt y BP deben coincidir");
    CHECK(dRO < 1e-6L, name + ": GBPopt y GBP real deben coincidir");
    if (is_tree) CHECK(eO < 1e-6L, name + ": GBPopt exacto en arbol");
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Params p;
    p.T = 3;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;

    run_case(Graph::path(3), p, Observation{{UNKNOWN, UNKNOWN, UNKNOWN}},
             "camino 3, sin observar", true);
    run_case(Graph::path(4), p,
             Observation{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}},
             "camino 4, sin observar", true);
    {
        Graph G = Graph::path(4);
        run_case(G, p, sim_observation(G, p, 123, 2), "camino 4, condicionado",
                 true);
    }
    run_case(Graph::cycle(3), p, Observation{{UNKNOWN, UNKNOWN, UNKNOWN}},
             "triangulo, sin observar", false);
    run_case(Graph::cycle(4), p,
             Observation{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}},
             "ciclo 4, sin observar", false);

    // Parametros heterogeneos por nodo y arista.
    {
        Graph G = Graph::path(4);
        Params h = p;
        h.lam = vvld(4, vld(4, 0.5L));
        for (int u = 0; u < 4; ++u)
            for (int v = 0; v < 4; ++v)
                h.lam[u][v] = 0.2L + 0.1L * ((u + 2 * v) % 4);
        h.mu_i = {0.3L, 0.5L, 0.4L, 0.6L};
        h.gamma_i = {0.1L, 0.2L, 0.15L, 0.25L};
        run_case(G, h, sim_observation(G, h, 777, 2),
                 "camino 4, heterogeneo", true);
    }

    if (g_fails == 0) {
        cout << "OK: GBP real optimizado coincide con GBP real, BP y exacta\n";
        return 0;
    }
    cerr << g_fails << " test(s) fallaron\n";
    return 1;
}
