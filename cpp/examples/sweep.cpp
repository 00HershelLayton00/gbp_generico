// Barrido automatico: arboles aleatorios y grafos con ciclos.
// Compara A = BP del articulo (sir_bp) vs B = GBP/PTC de tarea01 (sir_gbp),
// y contra la posterior exacta en los casos donde es viable.
//
// Salida: tabla resumen por tipo/tamano + CSV para graficar despues.

#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp.hpp"

#include <fstream>

using namespace sir;

struct Metrics {
    string type;
    int n = 0, m = 0, T = 0;
    ld lambda = 0, mu = 0, gamma = 0;
    int obs_kind = 0;
    uint64_t seed = 0;
    ld dAB_max = 0, dAB_mean = 0;
    ld dAE_max = 0, dAE_mean = 0;
    ld dBE_max = 0, dBE_mean = 0;
    ld seedAB = 0, seedAE = 0, seedBE = 0;
    bool convA = false, convB = false;
    int itA = 0, itB = 0;
    bool has_exact = false;
};

static void ptdiff(const vector<vld>& a, const vector<vld>& b, int n, int T,
                   ld& mx, ld& mean) {
    mx = 0.0L;
    ld s = 0.0L;
    ll cnt = 0;
    for (int i = 0; i < n; ++i)
        for (ll tau = 0; tau <= T + 1; ++tau) {
            ld d = fabsl(a[i][tau] - b[i][tau]);
            mx = max(mx, d);
            s += d;
            ++cnt;
        }
    mean = cnt ? s / (ld)cnt : 0.0L;
}

static ld vdiff(const vld& a, const vld& b) {
    ld d = 0.0L;
    for (size_t i = 0; i < a.size(); ++i) d = max(d, fabsl(a[i] - b[i]));
    return d;
}

static Params make_params(int T, uint64_t seed) {
    mt19937_64 rng(seed);
    auto u01 = [&]() { return (ld)(rng() % 10000) / 10000.0L; };
    Params p;
    p.T = T;
    p.lambda = 0.40L + 0.30L * u01(); // [0.40, 0.70)
    p.mu = 0.30L + 0.40L * u01();     // [0.30, 0.70)
    p.gamma = 0.10L + 0.10L * u01();  // [0.10, 0.20)
    return p;
}

static Observation make_obs(const Graph& G, const Params& p, uint64_t seed,
                            int kind) {
    Observation obs;
    obs.state.assign(G.n, UNKNOWN);
    if (kind == 0) return obs;

    mt19937_64 rng(seed);
    for (int attempt = 0; attempt < 5000; ++attempt) {
        Trajectory tr = simulate(G, p, rng);
        int nonS = 0;
        for (int i = 0; i < G.n; ++i) nonS += (tr.stateT[i] != S);
        if (nonS == 0 && attempt + 1 < 5000) continue;
        for (int i = 0; i < G.n; ++i) obs.state[i] = (int)tr.stateT[i];
        break;
    }
    if (kind == 2) {
        mt19937_64 r2(seed ^ 0x5555555555555555ULL);
        for (int i = 0; i < G.n; ++i)
            if (r2() % 100 < 30) obs.state[i] = UNKNOWN;
    }
    return obs;
}

static ld log10_upper_states(const Observation& obs, int T) {
    ld s = 0.0L;
    for (int o : obs.state) {
        ld per;
        if (o == S) per = 1.0L;
        else if (o == UNKNOWN) per = (ld)(T + 2) * (ld)(T + 2);
        else per = (ld)(T + 1) * (ld)(T + 2);
        s += log10l(per);
    }
    return s;
}

static Metrics run_case(const string& type, const Graph& G, const Params& p,
                        const Observation& obs, uint64_t seed) {
    Metrics r;
    r.type = type;
    r.n = G.n; r.m = G.m();
    r.T = p.T;
    r.lambda = p.lambda; r.mu = p.mu; r.gamma = p.gamma;
    r.seed = seed;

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

    r.convA = A.converged;
    r.convB = B.converged;
    r.itA = A.iters;
    r.itB = B.iters;
    ptdiff(A.P_t, B.P_t, G.n, p.T, r.dAB_max, r.dAB_mean);
    r.seedAB = vdiff(A.P_seed, B.P_seed);

    if (log10_upper_states(obs, p.T) < 7.7L) { // presupuesto ~5e7 estados
        Posterior ex = exact_posterior(G, p, obs);
        r.has_exact = true;
        ptdiff(A.P_t, ex.P_t, G.n, p.T, r.dAE_max, r.dAE_mean);
        ptdiff(B.P_t, ex.P_t, G.n, p.T, r.dBE_max, r.dBE_mean);
        r.seedAE = vdiff(A.P_seed, ex.P_seed);
        r.seedBE = vdiff(B.P_seed, ex.P_seed);
    }
    return r;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    const int T = 3;
    const int trials = 10;
    uint64_t seed0 = 1234567;

    vector<Metrics> all;
    auto add = [&](const string& type, int n, int extra, bool regular) {
        for (int t = 0; t < trials; ++t) {
            uint64_t seed = seed0 + (uint64_t)n * 1000003ULL +
                            (uint64_t)t * 7919ULL +
                            (uint64_t)(extra * 131 + (regular ? 17 : 0));
            Graph G;
            try {
                if (type == "tree")
                    G = Graph::random_tree(n, seed);
                else if (type == "reg3")
                    G = Graph::random_regular(n, 3, seed);
                else
                    G = Graph::random_cyclic(n, extra, seed);
            } catch (...) {
                continue;
            }
            Params p = make_params(T, seed ^ 0xabc123ULL);
            int kind = t % 3; // 0 sin observar, 1 snapshot, 2 snapshot+dropout
            Observation obs = make_obs(G, p, seed ^ 0xdef456ULL, kind);
            Metrics r = run_case(type, G, p, obs, seed);
            r.obs_kind = kind;
            all.push_back(r);
        }
    };

    for (int n = 4; n <= 12; n += (n < 6 ? 1 : 2)) add("tree", n, 0, false);
    for (int n = 4; n <= 8; ++n) add("cyc1", n, 1, false);
    for (int n = 4; n <= 7; ++n) add("cyc2", n, 2, false);
    for (int n : {4, 6, 8}) add("reg3", n, 0, true);

    // CSV
    ofstream csv("sweep_results.csv");
    csv << "type,n,m,T,lambda,mu,gamma,obs_kind,seed,"
           "dAB_max,dAB_mean,dAE_max,dAE_mean,dBE_max,dBE_mean,"
           "seedAB,seedAE,seedBE,convA,convB,itA,itB,has_exact\n";
    csv << setprecision(17);
    for (const auto& r : all) {
        csv << r.type << "," << r.n << "," << r.m << "," << r.T << ","
            << (double)r.lambda << "," << (double)r.mu << ","
            << (double)r.gamma << "," << r.obs_kind << "," << r.seed << ","
            << (double)r.dAB_max << "," << (double)r.dAB_mean << ","
            << (double)r.dAE_max << "," << (double)r.dAE_mean << ","
            << (double)r.dBE_max << "," << (double)r.dBE_mean << ","
            << (double)r.seedAB << "," << (double)r.seedAE << ","
            << (double)r.seedBE << "," << r.convA << "," << r.convB << ","
            << r.itA << "," << r.itB << "," << r.has_exact << "\n";
    }
    csv.close();

    // Resumen por (tipo, n)
    struct Agg {
        int cnt = 0, exact = 0, convA = 0, convB = 0;
        ld dAB_max = 0, dAB_sum = 0;
        ld dAE_max = 0, dAE_sum = 0, cntE = 0;
        ld dBE_max = 0, dBE_sum = 0, cntBE = 0;
    };
    map<pair<string, int>, Agg> agg;
    for (const auto& r : all) {
        auto& a = agg[{r.type, r.n}];
        ++a.cnt;
        a.convA += r.convA;
        a.convB += r.convB;
        a.dAB_max = max(a.dAB_max, r.dAB_max);
        a.dAB_sum += r.dAB_max;
        if (r.has_exact) {
            ++a.exact;
            a.dAE_max = max(a.dAE_max, r.dAE_max);
            a.dAE_sum += r.dAE_max;
            a.cntE += 1;
            a.dBE_max = max(a.dBE_max, r.dBE_max);
            a.dBE_sum += r.dBE_max;
            a.cntBE += 1;
        }
    }

    cout << fixed << setprecision(4);
    cout << "tipo   n  casos exact  dAB_max(medio) dAB_max(max) "
            "dAE_max(medio) convA convB\n";
    cout << "----- -- ----- -----  --------------- ----------- "
            "-------------- ----- -----\n";
    for (auto& kv : agg) {
        const auto& a = kv.second;
        ld mAB = a.cnt ? a.dAB_sum / a.cnt : 0.0L;
        ld mAE = a.cntE ? a.dAE_sum / a.cntE : 0.0L;
        cout << setw(5) << left << kv.first.first << " " << setw(2)
             << kv.first.second << " " << setw(5) << a.cnt << " " << setw(5)
             << a.exact << "  " << setw(15) << (double)mAB << " "
             << setw(11) << (double)a.dAB_max << " " << setw(14)
             << (double)mAE << " " << setw(5) << a.convA << " " << a.convB
             << "\n";
    }

    int badAB = 0, badConv = 0;
    for (const auto& r : all) {
        if (r.dAB_max > 1e-6L) ++badAB;
        if (!r.convA || !r.convB) ++badConv;
    }
    cout << "\nTotal casos: " << all.size()
         << "   A!=B (>1e-6): " << badAB
         << "   no convergen: " << badConv << "\n";
    cout << "CSV escrito en sweep_results.csv\n";

    return (badAB == 0) ? 0 : 1;
}
