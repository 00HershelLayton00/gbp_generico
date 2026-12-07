#include "sir.hpp"
#include "sir_bp.hpp"

using namespace sir;

static void report(const Graph& G, const Params& p, const Observation& obs,
                   const string& name) {
    Posterior ex = exact_posterior(G, p, obs);
    BPParams bpp;
    bpp.max_iters = 5000;
    bpp.tol = 1e-12L;
    bpp.damping = 0.4L;
    bpp.compute_free_energy = true;
    bpp.fe_max_degree = 2;
    BPResult r = bp(G, p, obs, bpp);

    ld d = 0.0L;
    for (int i = 0; i < G.n; ++i)
        for (ll tau = 0; tau <= p.T + 1; ++tau)
            d = max(d, fabsl(ex.P_t[i][tau] - r.P_t[i][tau]));

    cout << "=== " << name << " ===\n";
    cout << "  BP converged=" << r.converged << "  iters=" << r.iters
         << "  residual=" << (double)r.residual << "\n";
    cout << "  max |P_t(BP) - P_t(exacta)| = " << (double)d << "\n";
    cout << "  logZ BP=" << (double)r.logZ << "  logZ exacto="
         << (double)ex.logZ << "  dif=" << (double)fabsl(r.logZ - ex.logZ)
         << "\n";
    cout << "   i | P(semilla) exacta | P(semilla) BP\n";
    cout << "  ---+-------------------+--------------\n";
    for (int i = 0; i < G.n; ++i)
        cout << "   " << i << " |      " << fixed << setprecision(4)
             << (double)ex.P_seed[i] << "       |    "
             << (double)r.P_seed[i] << "\n";
    cout << "\n";
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Params p;
    p.T = 4;
    p.lambda = 0.6L;
    p.mu = 0.5L;
    p.gamma = 0.15L;

    // Arbol: BP debe ser exacto.
    {
        Graph G = Graph::path(4);
        mt19937_64 rng(99);
        Trajectory tr = simulate(G, p, rng);
        Observation obs;
        obs.state.assign(G.n, UNKNOWN);
        for (int i = 0; i < G.n; ++i) obs.state[i] = (int)tr.stateT[i];
        report(G, p, obs, "Camino de 4 (arbol, observacion condicionada)");
    }

    // Ciclo: BP es aproximado (aqui se ve el error de R1).
    {
        Graph G = Graph::cycle(4);
        Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN}};
        report(G, p, obs, "Ciclo de 4 (sin observar)");
    }

    return 0;
}
