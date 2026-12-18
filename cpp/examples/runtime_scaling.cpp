// Estudio numerico del coste computacional como funcion de N.
// Compara, para las mismas redes y observaciones:
//   - BP del modelo efectivo (sir_bp.cpp)
//   - GBP/PTC real de 6 componentes (sir_gbp_real.cpp)
//   - GBP/PTC real optimizado (sir_gbp_real_optimizado.cpp)
// Escribe un CSV con una fila por (N, repeticion, algoritmo) y resume por
// pantalla. El tiempo medido incluye la llamada completa al solver.

#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp_real.hpp"
#include "sir_gbp_real_optimizado.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

using namespace sir;
using Clock = std::chrono::steady_clock;

struct Config {
    vector<int> Ns = {6, 8, 10, 12, 16, 20, 24, 30, 36, 40};
    int T = 3;
    int k = 3;
    int reps = 5;
    int max_iters = 800;
    ld tol = 1e-10L;
    ld damping = 0.3L;
    ld lambda = 0.5L;
    ld mu = 0.5L;
    uint64_t seed0 = 20261218ULL;
    string out = "runtime_vs_N.csv";
    bool append = false;
    string obs_mode = "snapshot"; // snapshot | unknown
};

struct Row {
    int N = 0, m = 0, T = 0, k = 0, rep = 0;
    string alg;
    double seconds = 0.0;
    int iters = 0;
    bool converged = false;
    ld residual = 0.0L;
};

static double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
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
        if (key == "--T") cfg.T = stoi(next());
        else if (key == "--k") cfg.k = stoi(next());
        else if (key == "--reps") cfg.reps = stoi(next());
        else if (key == "--iters") cfg.max_iters = stoi(next());
        else if (key == "--tol") cfg.tol = stold(next());
        else if (key == "--damping") cfg.damping = stold(next());
        else if (key == "--lambda") cfg.lambda = stold(next());
        else if (key == "--mu") cfg.mu = stold(next());
        else if (key == "--seed") cfg.seed0 = stoull(next());
        else if (key == "--out") cfg.out = next();
        else if (key == "--obs") cfg.obs_mode = next();
        else if (key == "--append") cfg.append = true;
        else if (key == "--Ns") {
            cfg.Ns.clear();
            string v = next();
            stringstream ss(v);
            string tok;
            while (getline(ss, tok, ',')) cfg.Ns.push_back(stoi(tok));
        } else {
            throw runtime_error("argumento desconocido: " + key);
        }
    }

    vector<Row> rows;
    auto run_alg = [&](const string& alg, int N, int m, int rep, auto&& fn,
                       int& iters, bool& conv, ld& residual) {
        auto t0 = Clock::now();
        auto res = fn();
        double dt = secs_since(t0);
        iters = res.iters;
        conv = res.converged;
        residual = res.residual;
        Row r;
        r.N = N; r.m = m; r.T = cfg.T; r.k = cfg.k; r.rep = rep;
        r.alg = alg;
        r.seconds = dt;
        r.iters = iters;
        r.converged = conv;
        r.residual = residual;
        rows.push_back(r);
    };

    for (int N : cfg.Ns) {
        if (N <= cfg.k) continue;
        for (int rep = 0; rep < cfg.reps; ++rep) {
            uint64_t seed_graph =
                cfg.seed0 + (uint64_t)N * 1000003ULL + (uint64_t)rep * 7919ULL;
            Graph G;
            try {
                G = Graph::random_regular(N, cfg.k, seed_graph);
            } catch (...) {
                continue;
            }

            Params p;
            p.T = cfg.T;
            p.lambda = cfg.lambda;
            p.mu = cfg.mu;
            p.gamma = 1.0L / (ld)N;

            Observation obs;
            obs.state.assign(N, UNKNOWN);
            if (cfg.obs_mode == "snapshot") {
                mt19937_64 rng(seed_graph ^ 0x9e3779b97f4a7c15ULL);
                int true_seed = (int)(rng() % (uint64_t)N);
                Trajectory tr = simulate(G, p, rng, true_seed);
                for (int i = 0; i < N; ++i)
                    obs.state[i] = (int)tr.stateT[i];
            }

            auto run_one = [&](int alg_id) {
                int iters = 0; bool conv = false; ld residual = 0.0L;
                if (alg_id == 0) {
                    BPParams ap;
                    ap.max_iters = cfg.max_iters;
                    ap.tol = cfg.tol;
                    ap.damping = cfg.damping;
                    run_alg("BP", N, G.m(), rep,
                            [&]() { return bp(G, p, obs, ap); },
                            iters, conv, residual);
                } else if (alg_id == 1) {
                    GBPRealOptParams go;
                    go.max_iters = cfg.max_iters;
                    go.tol = cfg.tol;
                    go.damping = cfg.damping;
                    go.check_support = false;
                    run_alg("GBP_opt", N, G.m(), rep,
                            [&]() { return gbp_real_optimizado(G, p, obs, go); },
                            iters, conv, residual);
                } else {
                    GBPRealParams gr;
                    gr.max_iters = cfg.max_iters;
                    gr.tol = cfg.tol;
                    gr.damping = cfg.damping;
                    gr.check_support = false;
                    run_alg("GBP_real", N, G.m(), rep,
                            [&]() { return gbp_real(G, p, obs, gr); },
                            iters, conv, residual);
                }
            };
            for (int a = 0; a < 3; ++a) run_one(a);
        }
    }

    // CSV
    {
        bool exists = (bool)ifstream(cfg.out).good();
        ofstream csv(cfg.out, cfg.append ? ios::app : ios::trunc);
        if (!cfg.append || !exists)
            csv << "N,m,T,k,rep,algorithm,seconds,iters,converged,residual\n";
        csv << setprecision(17);
        for (const Row& r : rows) {
            csv << r.N << "," << r.m << "," << r.T << "," << r.k << ","
                << r.rep << "," << r.alg << "," << r.seconds << ","
                << r.iters << "," << (int)r.converged << ","
                << (double)r.residual << "\n";
        }
    }

    // Resumen por (N, algoritmo): media y desviacion de tiempo e iteraciones.
    struct Agg {
        int cnt = 0, conv = 0;
        double sum_t = 0.0, sum_t2 = 0.0;
        double sum_it = 0.0;
    };
    map<pair<int, string>, Agg> agg;
    for (const Row& r : rows) {
        auto& a = agg[{r.N, r.alg}];
        ++a.cnt;
        a.conv += r.converged ? 1 : 0;
        a.sum_t += r.seconds;
        a.sum_t2 += r.seconds * r.seconds;
        a.sum_it += r.iters;
    }

    cout << "T=" << cfg.T << " k=" << cfg.k << " reps=" << cfg.reps
         << " lambda=" << (double)cfg.lambda << " mu=" << (double)cfg.mu
         << " tol=" << (double)cfg.tol << " damping=" << (double)cfg.damping
         << " max_iters=" << cfg.max_iters << "\n\n";
    cout << setw(4) << "N" << "  " << setw(14) << "BP_mean(s)"
         << setw(6) << "conv" << "  " << setw(14) << "GBP_opt_mean(s)"
         << setw(6) << "conv" << "  " << setw(14) << "GBP_real_mean(s)"
         << setw(6) << "conv" << "\n";
    cout << fixed << setprecision(6);
    for (int N : cfg.Ns) {
        auto get = [&](const string& alg) -> Agg {
            auto it = agg.find({N, alg});
            return it == agg.end() ? Agg{} : it->second;
        };
        Agg b = get("BP"), o = get("GBP_opt"), r = get("GBP_real");
        auto mean = [](double s, int c) { return c ? s / c : 0.0; };
        if (b.cnt == 0 && o.cnt == 0 && r.cnt == 0) continue;
        cout << setw(4) << N << "  " << setw(14) << mean(b.sum_t, b.cnt)
             << setw(6) << b.conv << "/" << b.cnt << "  "
             << setw(14) << mean(o.sum_t, o.cnt)
             << setw(6) << o.conv << "/" << o.cnt << "  "
             << setw(14) << mean(r.sum_t, r.cnt)
             << setw(6) << r.conv << "/" << r.cnt << "\n";
    }
    cout << "\nCSV escrito en " << cfg.out << "\n";
    return 0;
}
