// Compara, en redes pequenas, tres formulaciones:
//   A = BP del articulo (modelo efectivo, 3 componentes)
//   B = GBP/PTC reducido (sir_gbp, 3 componentes)
//   R = GBP/PTC real (sir_gbp_real, 6 componentes, sin cambiar variables)
// y, cuando es viable, la posterior exacta por enumeracion.
//
// El objetivo es verificar numericamente la equivalencia demostrada:
// R debe coincidir con A (y con exacta en arboles).

#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp.hpp"
#include "sir_gbp_real.hpp"

using namespace sir;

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

static void run(const Graph& G, const Params& p, const Observation& obs,
                const string& name) {
    Posterior ex = exact_posterior(G, p, obs);

    BPParams ap;
    ap.max_iters = 5000;
    ap.tol = 1e-11L;
    ap.damping = 0.3L;
    BPResult A = bp(G, p, obs, ap);

    GBPParams gp3;
    gp3.max_iters = 5000;
    gp3.tol = 1e-11L;
    gp3.damping = 0.3L;
    GBPResult B = gbp(G, p, obs, gp3);

    GBPRealParams gr;
    gr.max_iters = 5000;
    gr.tol = 1e-11L;
    gr.damping = 0.3L;
    gr.check_support = true;
    GBPRealResult R = gbp_real(G, p, obs, gr);

    const ld eA = maxdiff_t(A.P_t, ex.P_t, G.n, p.T);
    const ld eR = maxdiff_t(R.P_t, ex.P_t, G.n, p.T);
    const ld dAR = maxdiff_t(A.P_t, R.P_t, G.n, p.T);
    const ld sAR = maxdiff_v(A.P_seed, R.P_seed);

    cout << "=== " << name << " (n=" << G.n << ", T=" << p.T << ") ===\n";
    cout << "  BP      : conv=" << A.converged << " it=" << A.iters
         << " res=" << (double)A.residual << "\n";
    cout << "  GBPred  : conv=" << B.converged << " it=" << B.iters << "\n";
    cout << "  GBPreal : conv=" << R.converged << " it=" << R.iters
         << " res=" << (double)R.residual << "\n";
    cout << "  exact-vs-BP   max|P_t| = " << (double)eA << "\n";
    cout << "  exact-vs-real max|P_t| = " << (double)eR << "\n";
    cout << "  BP-vs-real    max|P_t| = " << (double)dAR
         << "   max|Pseed| = " << (double)sAR << "\n";
    cout << "  soporte: ok=" << R.support_ok
         << " max_dev=" << (double)R.support_max_dev << "\n\n";
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Params p;
    p.T = 3;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;

    run(Graph::path(3), p,
        Observation{{UNKNOWN, UNKNOWN, UNKNOWN}}, "camino 3, sin observar");
    run(Graph::path(4), p,
        Observation{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}},
        "camino 4, sin observar");
    {
        Graph G = Graph::path(4);
        run(G, p, sim_observation(G, p, 123, 2), "camino 4, condicionado");
    }
    run(Graph::cycle(3), p,
        Observation{{UNKNOWN, UNKNOWN, UNKNOWN}}, "triangulo, sin observar");
    run(Graph::cycle(4), p,
        Observation{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}},
        "ciclo 4, sin observar");

    return 0;
}
