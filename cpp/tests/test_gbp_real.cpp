#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp.hpp"
#include "sir_gbp_real.hpp"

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

// Comprueba GBPreal contra BP(effectivo) y, en arboles, contra la exacta.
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

    const ld dAR = maxdiff_t(A.P_t, R.P_t, G.n, p.T);
    const ld sAR = maxdiff_v(A.P_seed, R.P_seed);
    const ld eR = maxdiff_t(R.P_t, ex.P_t, G.n, p.T);

    cout << "=== " << name << " ===\n";
    cout << "  GBPreal: conv=" << R.converged << " it=" << R.iters
         << " res=" << (double)R.residual << "\n";
    cout << "  BP-vs-real max|P_t|=" << (double)dAR
         << "  max|Pseed|=" << (double)sAR << "\n";
    cout << "  exact-vs-real max|P_t|=" << (double)eR << "\n";
    cout << "  soporte: ok=" << R.support_ok
         << " max_dev=" << (double)R.support_max_dev << "\n\n";

    CHECK(R.converged, name + ": GBPreal debe converger");
    CHECK(R.support_ok, name + ": el mensaje debe depender solo del triplete");
    CHECK(dAR < 1e-6L, name + ": GBPreal y BP deben coincidir");
    CHECK(sAR < 1e-6L, name + ": P_seed GBPreal y BP deben coincidir");
    if (is_tree) {
        CHECK(eR < 1e-6L, name + ": GBPreal debe ser exacta en arbol");
    } else {
        CHECK(eR < 0.30L, name + ": GBPreal cerca de la exacta en ciclo");
    }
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

    if (g_fails == 0) {
        cout << "OK: GBP real (6 componentes) coincide con BP efectivo y, en "
                "arboles, con la exacta\n";
        return 0;
    }
    cerr << g_fails << " test(s) fallaron\n";
    return 1;
}
