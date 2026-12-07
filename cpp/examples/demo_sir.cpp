#include "sir.hpp"

using namespace sir;

static const char* obs_name(int o) {
    switch (o) {
        case S: return "S";
        case I: return "I";
        case R: return "R";
        default: return "?";
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    // ------------------------------------------------------------------
    // 1) Inferencia exacta del paciente cero en un grafo pequeno
    // ------------------------------------------------------------------
    Graph G = Graph::path(4);
    Params p;
    p.T = 5;
    p.lambda = 0.7L;
    p.mu = 0.4L;
    p.gamma = 0.10L;

    mt19937_64 rng(2024);
    // Buscamos una realizacion informativa: una sola semilla y observacion
    // mixta (al menos un S y un R/I).
    Trajectory tr;
    for (int attempt = 0; attempt < 200000; ++attempt) {
        tr = simulate(G, p, rng);
        int seeds = 0, ns = 0, nr = 0;
        for (int i = 0; i < G.n; ++i) {
            seeds += tr.seed[i];
            ns += (tr.stateT[i] == S);
            nr += (tr.stateT[i] == R || tr.stateT[i] == I);
        }
        if (seeds == 1 && ns >= 1 && nr >= 2) break;
    }

    cout << "=== SIR: inferencia exacta del paciente cero ===\n";
    cout << "Red: camino de " << G.n << " nodos\n";
    cout << "lambda=" << (double)p.lambda << "  mu=" << (double)p.mu
         << "  gamma=" << (double)p.gamma << "  T=" << p.T << "\n\n";

    cout << "Realizacion simulada:\n";
    cout << "  i |   t_i |   g_i | semilla | estado(T)\n";
    cout << " ---+-------+-------+---------+----------\n";
    for (int i = 0; i < G.n; ++i) {
        cout << "  " << i << " | ";
        if (tr.t[i] >= INF_TIME / 2) cout << "   inf";
        else cout << setw(5) << tr.t[i];
        cout << " | ";
        if (tr.g[i] >= INF_TIME / 2) cout << "   inf";
        else cout << setw(5) << tr.g[i];
        cout << " |   " << tr.seed[i] << "     |    "
             << obs_name((int)tr.stateT[i]) << "\n";
    }

    Observation obs;
    obs.state.assign(G.n, UNKNOWN);
    for (int i = 0; i < G.n; ++i) obs.state[i] = (int)tr.stateT[i];

    cout << "\nObservacion x^T = [";
    for (int i = 0; i < G.n; ++i)
        cout << (i ? ", " : "") << obs_name(obs.state[i]);
    cout << "]\n";

    Posterior post = exact_posterior(G, p, obs);
    cout << "Posterior exacta: log Z = " << (double)post.logZ << "\n\n";

    cout << "  i | P(semilla) |  P(t_i=0)  P(t_i=1) ... P(t_i>T)\n";
    cout << " ---+-------------+---------------------------------\n";
    for (int i = 0; i < G.n; ++i) {
        cout << "  " << i << " |   " << fixed << setprecision(4)
             << (double)post.P_seed[i] << "    |  ";
        for (ll tau = 0; tau <= p.T + 1; ++tau) {
            cout << fixed << setprecision(3) << (double)post.P_t[i][tau];
            if (tau == p.T + 1) cout << " (t>T)";
            cout << "  ";
        }
        cout << "\n";
    }

    vector<int> order(G.n);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) {
        return post.P_seed[a] > post.P_seed[b];
    });
    cout << "\nRanking por P(semilla): ";
    for (int i : order) cout << i << " (" << fixed << setprecision(3)
                             << (double)post.P_seed[i] << ")  ";
    cout << "\n";
    for (int i = 0; i < G.n; ++i)
        if (tr.seed[i])
            cout << "Semilla verdadera: " << i << "  (rank "
                 << (find(order.begin(), order.end(), i) - order.begin() + 1)
                 << ")\n";

    // ------------------------------------------------------------------
    // 2) Comprobacion modelo exacto vs simulacion (estados en T)
    // ------------------------------------------------------------------
    cout << "\n=== Comprobacion modelo exacto vs simulacion ===\n";
    Graph G2 = Graph::path(3);
    Params q;
    q.T = 5;
    q.lambda = 0.5L;
    q.mu = 0.4L;
    q.gamma = 0.2L;
    Observation none{{UNKNOWN, UNKNOWN, UNKNOWN}};
    Posterior prior = exact_posterior(G2, q, none);

    const int M = 100000;
    mt19937_64 rng2(7);
    vvll cnt(3, vll(3, 0));
    for (int it = 0; it < M; ++it) {
        Trajectory s = simulate(G2, q, rng2);
        for (int i = 0; i < 3; ++i) cnt[i][s.stateT[i]]++;
    }
    cout << "  i | estado | exacto | simulado\n";
    cout << " ---+--------+--------+---------\n";
    for (int i = 0; i < 3; ++i) {
        ld ex[3] = {prior.P_S[i], prior.P_I[i], prior.P_R[i]};
        for (int e = 0; e < 3; ++e) {
            cout << "  " << i << " |   " << obs_name(e) << "    | "
                 << fixed << setprecision(4) << (double)ex[e] << " | "
                 << (double)cnt[i][e] / M << "\n";
        }
    }
    return 0;
}
