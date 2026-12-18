// Paciente cero: figuras 2c/2d (escala chica) con
//   A = BP del articulo (sir_bp)      B = GBP/PTC real (sir_gbp_real)
//   C = GBP/PTC real optimizado (sir_gbp_real_optimizado)
//
// Para cada lambda y cada epidemia simulada:
//   - se fija un unico origen verdadero al azar;
//   - se observa el snapshot completo en T;
//   - se corren A y B y se calcula P(t_i=0 | x^T);
//   - se mide acierto (top-1) y rank normalizado rank0 / N_IR.
//
// Salidas: tabla por lambda, tabla por tamano N_IR (panel c) y CSV
// patient_zero_fig2.csv (una fila por epidemia) para graficar con
// examples/plot_patient_zero.py.
//
// Compilar con -fopenmp para paralelizar sobre epidemias.

#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp_real.hpp"
#include "sir_gbp_real_optimizado.hpp"

#include <chrono>
#include <fstream>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace sir;

struct Row {
    ld lambda = 0, mu = 0;
    int N = 0, T = 0;
    uint64_t seed = 0;
    int true_seed = -1;
    int N_IR = 0;
    int rankA = 0, rankB = 0, rankC = 0;
    bool top1A = false, top1B = false, top1C = false;
    bool convA = false, convB = false, convC = false;
    int itA = 0, itB = 0, itC = 0;
    ld ptrueA = 0, ptrueB = 0, ptrueC = 0;
};

static constexpr ld kTieTol = 1e-8L;

static int rank0(const vld& p, int i0) {
    int r = 0;
    for (int i = 0; i < (int)p.size(); ++i)
        if (p[i] > p[i0] + kTieTol) ++r;
    return r;
}

static bool top1(const vld& p, int i0) {
    ld mx = *max_element(p.begin(), p.end());
    return p[i0] >= mx - kTieTol;
}

static Observation snapshot(const Graph& G, ld xi, mt19937_64& rng,
                            const Trajectory& tr) {
    Observation obs;
    obs.state.assign(G.n, UNKNOWN);
    uniform_real_distribution<ld> U(0.0L, 1.0L);
    for (int i = 0; i < G.n; ++i) {
        if (xi > 0.0L && U(rng) < xi) obs.state[i] = UNKNOWN;
        else obs.state[i] = (int)tr.stateT[i];
    }
    return obs;
}

struct Config {
    int N = 20;
    int k = 3;
    int T = 3;
    int M = 40;
    ld mu = 0.5L;
    ld xi = 0.0L;
    int iters = 400;
    ld tol = 1e-10L;
    ld damping = 0.3L;
    int threads = 0;
    uint64_t seed0 = 12345;
    vector<ld> lambdas = {0.1L, 0.2L, 0.3L, 0.4L, 0.5L};
    string out = "patient_zero_fig2.csv";
    bool append = false;
};

static ld mean_of(const vector<ld>& v) {
    ld s = 0.0L;
    for (ld x : v) s += x;
    return v.empty() ? 0.0L : s / (ld)v.size();
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Config cfg;
    for (int a = 1; a < argc; ++a) {
        string key = argv[a];
        auto next = [&]() -> string {
            if (a + 1 >= argc) throw runtime_error("falta valor para " + key);
            return argv[++a];
        };
        if (key == "--N") cfg.N = stoi(next());
        else if (key == "--k") cfg.k = stoi(next());
        else if (key == "--T") cfg.T = stoi(next());
        else if (key == "--M") cfg.M = stoi(next());
        else if (key == "--mu") cfg.mu = stold(next());
        else if (key == "--xi") cfg.xi = stold(next());
        else if (key == "--iters") cfg.iters = stoi(next());
        else if (key == "--tol") cfg.tol = stold(next());
        else if (key == "--damping") cfg.damping = stold(next());
        else if (key == "--threads") cfg.threads = stoi(next());
        else if (key == "--seed") cfg.seed0 = stoull(next());
        else if (key == "--out") cfg.out = next();
        else if (key == "--append") cfg.append = true;
        else if (key == "--lam") {
            cfg.lambdas.clear();
            string v = next();
            stringstream ss(v);
            string tok;
            while (getline(ss, tok, ',')) cfg.lambdas.push_back(stold(tok));
        } else {
            throw runtime_error("argumento desconocido: " + key);
        }
    }
#ifdef _OPENMP
    if (cfg.threads <= 0) cfg.threads = omp_get_max_threads();
#else
    cfg.threads = 1;
#endif

    const int L = (int)cfg.lambdas.size();
    const int total = L * cfg.M;
    vector<Row> rows(total);

    auto t0 = chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic) num_threads(cfg.threads)
    for (int idx = 0; idx < total; ++idx) {
        int li = idx / cfg.M;
        Row& r = rows[idx];
        r.lambda = cfg.lambdas[li];
        r.mu = cfg.mu;
        r.N = cfg.N;
        r.T = cfg.T;
        r.seed = cfg.seed0 + (uint64_t)idx * 1000003ULL;

        Params p;
        p.T = cfg.T;
        p.lambda = r.lambda;
        p.mu = cfg.mu;
        p.gamma = 1.0L / (ld)cfg.N;

        Graph G;
        try {
            G = Graph::random_regular(cfg.N, cfg.k, r.seed ^ 0x9e3779b97f4a7c15ULL);
        } catch (...) {
            r.true_seed = -1;
            continue;
        }

        mt19937_64 rng(r.seed);
        int true_seed = (int)(rng() % (uint64_t)cfg.N);
        r.true_seed = true_seed;
        Trajectory tr = simulate(G, p, rng, true_seed);
        Observation obs = snapshot(G, cfg.xi, rng, tr);
        for (int i = 0; i < cfg.N; ++i)
            r.N_IR += (tr.stateT[i] == I || tr.stateT[i] == R);

        BPParams ap;
        ap.max_iters = cfg.iters;
        ap.tol = cfg.tol;
        ap.damping = cfg.damping;
        BPResult A = bp(G, p, obs, ap);

        GBPRealParams gp;
        gp.max_iters = cfg.iters;
        gp.tol = cfg.tol;
        gp.damping = cfg.damping;
        gp.check_support = false;
        GBPRealResult B = gbp_real(G, p, obs, gp);

        GBPRealOptParams go;
        go.max_iters = cfg.iters;
        go.tol = cfg.tol;
        go.damping = cfg.damping;
        go.check_support = false;
        GBPRealOptResult C = gbp_real_optimizado(G, p, obs, go);

        r.convA = A.converged; r.convB = B.converged; r.convC = C.converged;
        r.itA = A.iters; r.itB = B.iters; r.itC = C.iters;
        r.rankA = rank0(A.P_seed, true_seed);
        r.rankB = rank0(B.P_seed, true_seed);
        r.rankC = rank0(C.P_seed, true_seed);
        r.top1A = top1(A.P_seed, true_seed);
        r.top1B = top1(B.P_seed, true_seed);
        r.top1C = top1(C.P_seed, true_seed);
        r.ptrueA = A.P_seed[true_seed];
        r.ptrueB = B.P_seed[true_seed];
        r.ptrueC = C.P_seed[true_seed];
    }
    ld secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

    // CSV por epidemia
    {
        bool exists = (bool)ifstream(cfg.out).good();
        ofstream csv(cfg.out, cfg.append ? ios::app : ios::trunc);
        if (!cfg.append || !exists)
            csv << "lambda,mu,N,T,seed,true_seed,N_IR,rankA,rankB,nrankA,nrankB,"
                   "top1A,top1B,convA,convB,itA,itB,ptrueA,ptrueB,"
                   "rankC,nrankC,top1C,convC,itC,ptrueC\n";
        csv.precision(17);
        for (const Row& r : rows) {
            if (r.true_seed < 0) continue;
            ld nrA = r.N_IR ? (ld)r.rankA / (ld)r.N_IR : 0.0L;
            ld nrB = r.N_IR ? (ld)r.rankB / (ld)r.N_IR : 0.0L;
            ld nrC = r.N_IR ? (ld)r.rankC / (ld)r.N_IR : 0.0L;
            csv << (double)r.lambda << "," << (double)r.mu << "," << r.N << ","
                << r.T << "," << r.seed << "," << r.true_seed << "," << r.N_IR
                << "," << r.rankA << "," << r.rankB << ","
                << (double)nrA << "," << (double)nrB << ","
                << (int)r.top1A << "," << (int)r.top1B << ","
                << (int)r.convA << "," << (int)r.convB << ","
                << r.itA << "," << r.itB << ","
                << (double)r.ptrueA << "," << (double)r.ptrueB << ","
                << r.rankC << "," << (double)nrC << ","
                << (int)r.top1C << "," << (int)r.convC << ","
                << r.itC << "," << (double)r.ptrueC << "\n";
        }
    }

    auto valid = [&](const Row& r) { return r.true_seed >= 0; };
    cout << fixed << setprecision(3);
    cout << "=== Paciente cero: BP (A) vs GBP/PTC real (B) vs GBP/PTC real optimizado (C) ===\n";
    cout << "N=" << cfg.N << " k=" << cfg.k << " T=" << cfg.T
         << " mu=" << (double)cfg.mu << " xi=" << (double)cfg.xi
         << " M=" << cfg.M << "/lambda  iters=" << cfg.iters
         << " threads=" << cfg.threads << "  tiempo=" << secs
         << "s\n\n" << setprecision(3);

    cout << "Panel 2d (por lambda)\n";
    cout << "lambda  N_IR/N   nrankA  nrankB  nrankC  hitA   hitB   hitC   convA  convB  convC\n";
    cout << "------  ------   ------  ------  ------  -----  -----  -----  -----  -----  -----\n";
    for (ld lam : cfg.lambdas) {
        vector<ld> nir, nrA, nrB, nrC, hA, hB, hC, cA, cB, cC;
        for (const Row& r : rows) {
            if (!valid(r) || r.lambda != lam) continue;
            nir.push_back((ld)r.N_IR / (ld)cfg.N);
            nrA.push_back(r.N_IR ? (ld)r.rankA / (ld)r.N_IR : 0.0L);
            nrB.push_back(r.N_IR ? (ld)r.rankB / (ld)r.N_IR : 0.0L);
            nrC.push_back(r.N_IR ? (ld)r.rankC / (ld)r.N_IR : 0.0L);
            hA.push_back(r.top1A ? 1.0L : 0.0L);
            hB.push_back(r.top1B ? 1.0L : 0.0L);
            hC.push_back(r.top1C ? 1.0L : 0.0L);
            cA.push_back(r.convA ? 1.0L : 0.0L);
            cB.push_back(r.convB ? 1.0L : 0.0L);
            cC.push_back(r.convC ? 1.0L : 0.0L);
        }
        cout << setw(6) << (double)lam << "  " << setw(7) << (double)mean_of(nir)
             << "  " << setw(7) << (double)mean_of(nrA)
             << "  " << setw(7) << (double)mean_of(nrB)
             << "  " << setw(7) << (double)mean_of(nrC)
             << "  " << setw(5) << (double)mean_of(hA)
             << "  " << setw(5) << (double)mean_of(hB)
             << "  " << setw(5) << (double)mean_of(hC)
             << "  " << setw(5) << (double)mean_of(cA)
             << "  " << setw(5) << (double)mean_of(cB)
             << "  " << setw(5) << (double)mean_of(cC) << "\n";
    }

    ld maxdiffAB = 0.0L, maxdiffAC = 0.0L, maxdiffBC = 0.0L;
    for (const Row& r : rows)
        if (valid(r)) {
            maxdiffAB = max(maxdiffAB, fabsl(r.ptrueA - r.ptrueB));
            maxdiffAC = max(maxdiffAC, fabsl(r.ptrueA - r.ptrueC));
            maxdiffBC = max(maxdiffBC, fabsl(r.ptrueB - r.ptrueC));
        }
    cout << "\nmax |P_A(true_seed) - P_B(true_seed)| = "
         << scientific << setprecision(3) << (double)maxdiffAB << "\n"
         << "max |P_A(true_seed) - P_C(true_seed)| = "
         << (double)maxdiffAC << "\n"
         << "max |P_B(true_seed) - P_C(true_seed)| = "
         << (double)maxdiffBC << fixed << setprecision(3) << "\n";

    cout << "\nPanel 2c (por lambda: N_IR medio vs acierto)\n";
    cout << "lambda   N_IR_medio   n     hitA   hitB   hitC\n";
    cout << "------   ----------  ----  -----  -----  -----\n";
    for (ld lam : cfg.lambdas) {
        vector<ld> nir, hA, hB, hC;
        for (const Row& r : rows) {
            if (!valid(r) || r.lambda != lam) continue;
            nir.push_back((ld)r.N_IR);
            hA.push_back(r.top1A ? 1.0L : 0.0L);
            hB.push_back(r.top1B ? 1.0L : 0.0L);
            hC.push_back(r.top1C ? 1.0L : 0.0L);
        }
        if (nir.empty()) continue;
        cout << setw(6) << (double)lam << "   " << setw(10) << (double)mean_of(nir)
             << "  " << setw(4) << nir.size()
             << "  " << setw(5) << (double)mean_of(hA)
             << "  " << setw(5) << (double)mean_of(hB)
             << "  " << setw(5) << (double)mean_of(hC) << "\n";
    }

    cout << "\nCSV: " << cfg.out << "\n";
    cout << "Graficar: .venv/bin/python examples/plot_patient_zero.py\n";
    return 0;
}
