// Runner de igualdad / convergencia / inferencia del origen.
// A = BP del articulo (sir_bp). B = GBP/PTC de tarea01 (sir_gbp).
// Escenarios: arboles grandes, RRG con ciclos, y pequenos casos con exacta.
//
// Metricas (se explican en el README del output):
//   dAB_Pt      : igualdad de marginales P(t_i) entre A y B
//   dAB_seed    : igualdad de P(semilla) entre A y B
//   convA/B     : si cada algoritmo converge
//   itA/B       : iteraciones
//   top1A/B     : acierta el origen verdadero (con empates)
//   nrankA/B    : rango normalizado del origen verdadero, (rank-1)/(N-1)
//   dAE/dBE     : error frente a la posterior exacta (solo casos exactos)
//   N_IR        : tamano del brote (I+R en T)

#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp.hpp"

#include <fstream>

using namespace sir;

struct Sample {
    ld dAB_Pt_max = 0, dAB_Pt_mean = 0, dAB_seed = 0;
    bool convA = false, convB = false;
    int itA = 0, itB = 0;
    bool top1A = false, top1B = false, top1E = false;
    int rankA = 0, rankB = 0, rankE = 0;
    bool has_exact = false;
    ld dAE_Pt_max = 0, dBE_Pt_max = 0;
    int true_seed = -1, N_IR = 0;
};

struct Agg {
    int M = 0, nExact = 0;
    int convA = 0, convB = 0;
    ld sumAB = 0, maxAB = 0, sumSeedAB = 0, maxSeedAB = 0;
    ld sumItA = 0, sumItB = 0;
    int top1A = 0, top1B = 0, top1E = 0;
    ld sumRankA = 0, sumRankB = 0, sumRankE = 0;
    ld sumAE = 0, maxAE = 0, sumBE = 0, maxBE = 0;
    ld sumNIR = 0;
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

static bool is_top1(const vld& p, int true_seed) {
    ld mx = *max_element(p.begin(), p.end());
    return p[true_seed] >= mx - 1e-12L;
}

static int rank_of(const vld& p, int true_seed) {
    int r = 1;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i] > p[true_seed] + 1e-12L) ++r;
    return r;
}

static Observation make_obs(const Graph& G, const Params& p, mt19937_64& rng,
                            int forced_seed, ld xi, Trajectory& tr_out) {
    tr_out = simulate(G, p, rng, forced_seed);
    Observation obs;
    obs.state.assign(G.n, UNKNOWN);
    for (int i = 0; i < G.n; ++i) obs.state[i] = (int)tr_out.stateT[i];
    if (xi > 0.0L) {
        mt19937_64 r2((uint64_t)rng() ^ 0x9e3779b97f4a7c15ULL);
        uniform_real_distribution<ld> U(0.0L, 1.0L);
        for (int i = 0; i < G.n; ++i)
            if (U(r2) < xi) obs.state[i] = UNKNOWN;
    }
    return obs;
}

static Sample run_one(const Graph& G, const Params& p, uint64_t seed, ld xi,
                      bool do_exact) {
    Sample s;
    mt19937_64 rng(seed);
    int true_seed = (int)(rng() % (uint64_t)G.n);

    Params ps = p;
    ps.gamma = 1.0L / (ld)G.n; // priori de semilla unica uniforme

    Trajectory tr;
    Observation obs = make_obs(G, ps, rng, true_seed, xi, tr);
    s.true_seed = true_seed;
    for (int i = 0; i < G.n; ++i) s.N_IR += (tr.stateT[i] == I || tr.stateT[i] == R);

    BPParams ap;
    ap.max_iters = 5000;
    ap.tol = 1e-10L;
    ap.damping = 0.3L;
    BPResult A = bp(G, ps, obs, ap);

    GBPParams gp;
    gp.max_iters = 5000;
    gp.tol = 1e-10L;
    gp.damping = 0.3L;
    GBPResult B = gbp(G, ps, obs, gp);

    s.convA = A.converged;
    s.convB = B.converged;
    s.itA = A.iters;
    s.itB = B.iters;
    ptdiff(A.P_t, B.P_t, G.n, p.T, s.dAB_Pt_max, s.dAB_Pt_mean);
    s.dAB_seed = vdiff(A.P_seed, B.P_seed);
    s.top1A = is_top1(A.P_seed, true_seed);
    s.top1B = is_top1(B.P_seed, true_seed);
    s.rankA = rank_of(A.P_seed, true_seed);
    s.rankB = rank_of(B.P_seed, true_seed);

    if (do_exact && log10_upper_states(obs, p.T) < 7.7L) {
        Posterior ex = exact_posterior(G, ps, obs);
        s.has_exact = true;
        s.dAE_Pt_max = 0;
        s.dBE_Pt_max = 0;
        ld mean_dummy;
        ptdiff(A.P_t, ex.P_t, G.n, p.T, s.dAE_Pt_max, mean_dummy);
        ptdiff(B.P_t, ex.P_t, G.n, p.T, s.dBE_Pt_max, mean_dummy);
        s.top1E = is_top1(ex.P_seed, true_seed);
        s.rankE = rank_of(ex.P_seed, true_seed);
    }
    return s;
}

static void accumulate(Agg& a, const Sample& s, int N) {
    ++a.M;
    a.convA += s.convA;
    a.convB += s.convB;
    a.sumAB += s.dAB_Pt_max;
    a.maxAB = max(a.maxAB, s.dAB_Pt_max);
    a.sumSeedAB += s.dAB_seed;
    a.maxSeedAB = max(a.maxSeedAB, s.dAB_seed);
    a.sumItA += s.itA;
    a.sumItB += s.itB;
    a.top1A += s.top1A;
    a.top1B += s.top1B;
    ld denom = (N > 1) ? (ld)(N - 1) : 1.0L;
    a.sumRankA += (ld)(s.rankA - 1) / denom;
    a.sumRankB += (ld)(s.rankB - 1) / denom;
    a.sumNIR += s.N_IR;
    if (s.has_exact) {
        ++a.nExact;
        a.sumAE += s.dAE_Pt_max;
        a.maxAE = max(a.maxAE, s.dAE_Pt_max);
        a.sumBE += s.dBE_Pt_max;
        a.maxBE = max(a.maxBE, s.dBE_Pt_max);
        a.top1E += s.top1E;
        a.sumRankE += (ld)(s.rankE - 1) / denom;
    }
}

static void print_row(const string& grupo, const string& tipo, int N, int T,
                      ld lambda, ld mu, ld xi, const Agg& a) {
    auto m = [](ld s, int n) { return n ? (double)(s / n) : 0.0; };
    (void)T;
    cout << left << setw(7) << grupo << " " << setw(5) << tipo << " N=" << setw(3)
         << N << " lam=" << fixed << setprecision(2) << (double)lambda
         << " mu=" << (double)mu << " xi=" << (double)xi << "  M=" << setw(3)
         << a.M << " exact=" << setw(2) << a.nExact
         << "  dAB=" << scientific << setprecision(2) << (double)a.maxAB
         << "  dSeed=" << (double)a.maxSeedAB
         << "  conv=" << fixed << setprecision(2)
         << (double)a.convA / a.M << "/" << (double)a.convB / a.M
         << "  it=" << setprecision(1) << (double)m(a.sumItA, a.M) << "/"
         << (double)m(a.sumItB, a.M)
         << "  top1=" << setprecision(2) << (double)a.top1A / a.M << "/"
         << (double)a.top1B / a.M
         << "  nrank=" << setprecision(3) << (double)m(a.sumRankA, a.M) << "/"
         << (double)m(a.sumRankB, a.M);
    if (a.nExact > 0) {
        cout << "  | exact: dAE=" << scientific << setprecision(2)
             << (double)a.maxAE << " top1=" << fixed << setprecision(2)
             << (double)a.top1E / a.nExact << " nrank=" << setprecision(3)
             << (double)m(a.sumRankE, a.nExact);
    }
    cout << "  N_IR=" << setprecision(1) << (double)m(a.sumNIR, a.M) << endl;
}

static void csv_row(ofstream& csv, const string& grupo, const string& tipo,
                    int N, int M, int T, ld lambda, ld mu, ld gamma, ld xi,
                    const Agg& a) {
    auto m = [](ld s, int n) { return n ? (double)(s / n) : 0.0; };
    (void)T;
    csv << grupo << "," << tipo << "," << N << "," << M << "," << T << ","
        << (double)lambda << "," << (double)mu << "," << (double)gamma << ","
        << (double)xi << "," << a.nExact << ","
        << (double)a.maxAB << "," << (double)m(a.sumAB, a.M) << ","
        << (double)a.maxSeedAB << ","
        << (double)a.convA / a.M << "," << (double)a.convB / a.M << ","
        << (double)m(a.sumItA, a.M) << "," << (double)m(a.sumItB, a.M) << ","
        << (double)a.top1A / a.M << "," << (double)a.top1B / a.M << ","
        << (a.nExact ? (double)a.top1E / a.nExact : 0.0) << ","
        << (double)m(a.sumRankA, a.M) << "," << (double)m(a.sumRankB, a.M) << ","
        << (a.nExact ? (double)m(a.sumRankE, a.nExact) : 0.0) << ","
        << (double)(a.nExact ? a.maxAE : 0) << ","
        << (double)(a.nExact ? a.maxBE : 0) << ","
        << (double)m(a.sumNIR, a.M) << "\n";
}

static Agg run_scenario(const Graph& G, const Params& p, int M, ld xi,
                        bool do_exact, uint64_t base_seed) {
    Agg a;
    for (int m = 0; m < M; ++m) {
        Sample s = run_one(G, p, base_seed + (uint64_t)m * 7919ULL, xi, do_exact);
        accumulate(a, s, G.n);
    }
    return a;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    ofstream csv("equality_results.csv");
    csv << "grupo,tipo,N,M,T,lambda,mu,gamma,xi,exact,"
           "dAB_max,dAB_mean,dSeed_max,convA,convB,itA,itB,"
           "top1A,top1B,top1E,nrankA,nrankB,nrankE,dAE_max,dBE_max,N_IR\n";
    csv << setprecision(17);

    cout << fixed;
    cout << "=== Igualdad A=BP articulo vs B=GBP/PTC. N_IR = brote (I+R en T). ===\n\n";

    // ------------------------------------------------------------------
    // 1) Arboles aleatorios grandes (T=5, mu=0.5, semilla unica)
    // ------------------------------------------------------------------
    cout << "[1] Arboles aleatorios (sin exacta; A vs B y recuperacion del origen)\n";
    for (int N : {20, 50, 100}) {
        int M = (N <= 20) ? 10 : (N <= 50 ? 5 : 3);
        for (ld xi : {0.0L, 0.3L}) {
            Params p;
            p.T = 5;
            p.lambda = 0.5L;
            p.mu = 0.5L;
            p.gamma = 1.0L / (ld)N;
            Graph G = Graph::random_tree(N, 1000ULL + (uint64_t)N * 31ULL +
                                                (uint64_t)(xi * 1000));
            Agg a = run_scenario(G, p, M, xi, false, 500000ULL + (uint64_t)N * 97ULL);
            print_row("tree", "tree", N, p.T, p.lambda, p.mu, xi, a);
            csv_row(csv, "tree", "tree", N, M, p.T, p.lambda, p.mu, p.gamma, xi, a);
        }
    }

    // ------------------------------------------------------------------
    // 2) RRG k=4 (ciclos, T=5, mu=0.5, semilla unica)
    // ------------------------------------------------------------------
    cout << "\n[2] RRG k=4 (ciclos; A vs B y recuperacion del origen)\n";
    for (int N : {8, 12, 20}) {
        int M = (N <= 8) ? 10 : (N <= 12 ? 5 : 3);
        for (ld lambda : {0.4L, 0.6L}) {
            Params p;
            p.T = 5;
            p.lambda = lambda;
            p.mu = 0.5L;
            p.gamma = 1.0L / (ld)N;
            Graph G;
            try {
                G = Graph::random_regular(N, 4, 2000ULL + (uint64_t)N * 31ULL +
                                                  (uint64_t)(lambda * 1000));
            } catch (...) {
                continue;
            }
            ld xi = 0.0L;
            Agg a = run_scenario(G, p, M, xi, false, 600000ULL + (uint64_t)N * 97ULL);
            print_row("rrg4", "reg4", N, p.T, p.lambda, p.mu, xi, a);
            csv_row(csv, "rrg4", "reg4", N, M, p.T, p.lambda, p.mu, p.gamma, xi, a);
        }
    }

    // ------------------------------------------------------------------
    // 3) Pequenos con exacta (T=3 para que la enumeracion sea viable)
    // ------------------------------------------------------------------
    cout << "\n[3] Pequenos con exacta (T=3; A=B=exacta en arboles)\n";
    for (int N : {4, 5}) {
        for (int tipo = 0; tipo < 2; ++tipo) {
            Params p;
            p.T = 3;
            p.lambda = 0.5L;
            p.mu = 0.5L;
            p.gamma = 1.0L / (ld)N;
            Graph G = (tipo == 0)
                          ? Graph::random_tree(N, 3000ULL + (uint64_t)N)
                          : Graph::cycle(N);
            int M = 5;
            ld xi = 0.0L;
            Agg a = run_scenario(G, p, M, xi, true, 700000ULL + (uint64_t)N * 13ULL +
                                                    (uint64_t)tipo);
            string t = (tipo == 0) ? "tree" : "cyc";
            print_row("exact", t, N, p.T, p.lambda, p.mu, xi, a);
            csv_row(csv, "exact", t, N, M, p.T, p.lambda, p.mu, p.gamma, xi, a);
        }
    }

    csv.close();
    cout << "\nCSV: equality_results.csv\n";
    return 0;
}
