// Paciente cero reanudable, configurable por input.txt.
// Lee la configuracion del archivo indicado (por defecto ./input.txt), escribe
// resultados en CSV de formato largo (una fila por epidemia y algoritmo) y, al
// reiniciarse, salta las filas ya presentes en el CSV. Pensado para corridas
// largas en servidor: cada fila se escribe y cierra inmediatamente.

#include "sir.hpp"
#include "sir_bp.hpp"
#include "sir_gbp_real.hpp"
#include "sir_gbp_real_optimizado.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_set>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace sir;
using Clock = std::chrono::steady_clock;

struct Config {
    string out = "patient_zero.csv";
    int N = 10;
    int T = 3;
    int k = 3;
    ld mu = 0.5L;
    ld xi = 0.0L;
    vector<ld> lambdas = {0.1L, 0.3L, 0.5L};
    int M = 5;
    int iters = 400;
    ld tol = 1e-10L;
    ld damping = 0.3L;
    int threads = 0;
    uint64_t seed0 = 12345;
    vector<string> algorithms = {"BP", "GBP_OPT"};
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

static string trim(const string& s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) ++a;
    while (b > a && isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

static vector<string> split(const string& s, char sep) {
    vector<string> out;
    string cur;
    stringstream ss(s);
    while (getline(ss, cur, sep)) out.push_back(trim(cur));
    return out;
}

static Config load_config(const string& path) {
    ifstream in(path);
    if (!in) throw runtime_error("No se puede abrir " + path);
    Config c;
    string line;
    while (getline(in, line)) {
        auto pos = line.find('#');
        if (pos != string::npos) line = line.substr(0, pos);
        line = trim(line);
        if (line.empty()) continue;
        auto eq = line.find('=');
        if (eq == string::npos) continue;
        string key = trim(line.substr(0, eq));
        string val = trim(line.substr(eq + 1));
        if (key == "out") c.out = val;
        else if (key == "N") c.N = stoi(val);
        else if (key == "T") c.T = stoi(val);
        else if (key == "k") c.k = stoi(val);
        else if (key == "mu") c.mu = stold(val);
        else if (key == "xi") c.xi = stold(val);
        else if (key == "M") c.M = stoi(val);
        else if (key == "iters") c.iters = stoi(val);
        else if (key == "tol") c.tol = stold(val);
        else if (key == "damping") c.damping = stold(val);
        else if (key == "threads") c.threads = stoi(val);
        else if (key == "seed0") c.seed0 = stoull(val);
        else if (key == "lambdas") {
            c.lambdas.clear();
            for (const string& t : split(val, ','))
                if (!t.empty()) c.lambdas.push_back(stold(t));
        } else if (key == "algorithms") {
            c.algorithms.clear();
            for (const string& t : split(val, ','))
                if (!t.empty()) c.algorithms.push_back(t);
        } else {
            throw runtime_error("clave desconocida en config: " + key);
        }
    }
    for (const string& a : c.algorithms)
        if (a != "BP" && a != "GBP_OPT" && a != "GBP_REAL")
            throw runtime_error("algoritmo desconocido: " + a);
    return c;
}

static string fmt(ld x) {
    ostringstream ss;
    ss << setprecision(17) << (double)x;
    return ss.str();
}

static string make_key(int N, int T, int k, ld mu, ld xi, ld lambda, int rep,
                       uint64_t seed, const string& alg) {
    return to_string(N) + "|" + to_string(T) + "|" + to_string(k) + "|" +
           fmt(mu) + "|" + fmt(xi) + "|" + fmt(lambda) + "|" +
           to_string(rep) + "|" + to_string(seed) + "|" + alg;
}

static const string kHeader =
    "N,T,k,mu,xi,lambda,rep,seed,true_seed,N_IR,algorithm,rank,nrank,top1,"
    "converged,iters,ptrue,seconds";

static unordered_set<string> load_done(const string& path) {
    unordered_set<string> done;
    ifstream in(path);
    if (!in) return done;
    string line;
    if (!getline(in, line)) return done; // vacio o solo cabecera
    while (getline(in, line)) {
        if (trim(line).empty()) continue;
        auto f = split(line, ',');
        if (f.size() < 18) continue;
        string key = f[0] + "|" + f[1] + "|" + f[2] + "|" + f[3] + "|" +
                     f[4] + "|" + f[5] + "|" + f[6] + "|" + f[7] + "|" + f[10];
        done.insert(key);
    }
    return done;
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    string cfg_path = (argc > 1) ? argv[1] : "input.txt";
    Config cfg = load_config(cfg_path);
#ifdef _OPENMP
    if (cfg.threads <= 0) cfg.threads = omp_get_max_threads();
#else
    cfg.threads = 1;
#endif

    // Cabecera si el CSV es nuevo o esta vacio.
    {
        ifstream probe(cfg.out);
        bool need_header = !probe.good();
        if (!need_header) {
            probe.seekg(0, ios::end);
            need_header = (probe.tellg() == 0);
        }
        if (need_header) {
            ofstream out(cfg.out);
            out << kHeader << "\n";
            out.flush();
        }
    }

    // Si una ejecucion anterior dejo una linea a medias sin '\n', cerrarla
    // para que la siguiente fila no se pegue a ella.
    {
        ifstream check(cfg.out, ios::binary);
        if (check) {
            check.seekg(0, ios::end);
            if (check.tellg() > 0) {
                check.seekg(-1, ios::end);
                char last = 0;
                check.get(last);
                if (last != '\n') {
                    ofstream fix(cfg.out, ios::app);
                    fix << "\n";
                    fix.flush();
                }
            }
        }
    }

    auto done = load_done(cfg.out);
    const int L = (int)cfg.lambdas.size();
    const int total_epid = L * cfg.M;
    const int total_tasks = total_epid * (int)cfg.algorithms.size();

    // Contar tareas ya hechas.
    int already = 0;
    for (int idx = 0; idx < total_epid; ++idx) {
        int li = idx / cfg.M;
        int rep = idx % cfg.M;
        uint64_t seed = cfg.seed0 + (uint64_t)idx * 1000003ULL;
        for (const string& alg : cfg.algorithms)
            if (done.count(make_key(cfg.N, cfg.T, cfg.k, cfg.mu, cfg.xi,
                                     cfg.lambdas[li], rep, seed, alg)))
                ++already;
    }
    if (already >= total_tasks) {
        cout << "Todo ya completado (" << already << "/" << total_tasks
             << "). Nada que hacer.\n";
        return 0;
    }

    cout << "Config: " << cfg_path << "  out=" << cfg.out
         << "  N=" << cfg.N << " T=" << cfg.T << " k=" << cfg.k
         << " mu=" << (double)cfg.mu << " xi=" << (double)cfg.xi
         << " M=" << cfg.M << "  lambdas=" << L
         << "  algorithms=" << cfg.algorithms.size()
         << "  threads=" << cfg.threads << "\n";
    cout << "Tareas: " << already << "/" << total_tasks
         << " ya hechas; faltan " << (total_tasks - already) << "\n";
    cout.flush();

    mutex write_mu;
    auto t_start = Clock::now();
    int completed_now = 0;

    auto append_row = [&](const string& line) {
        lock_guard<mutex> lk(write_mu);
        ofstream out(cfg.out, ios::app);
        out << line << "\n";
        out.flush();
        ++completed_now;
        cout << "[" << completed_now << " nuevas; " << (already + completed_now)
             << "/" << total_tasks << "] " << line << "\n";
        cout.flush();
    };

    // Orden intercalado: primero una repeticion de cada lambda, luego la
    // siguiente, etc. Asi una interrupcion temprana ya deja datos de todas las
    // lambdas. El indice idx (y por tanto la semilla) no cambia.
    vector<int> order;
    order.reserve((size_t)total_epid);
    for (int rep = 0; rep < cfg.M; ++rep)
        for (int li = 0; li < L; ++li)
            order.push_back(li * cfg.M + rep);

#pragma omp parallel for schedule(dynamic) num_threads(cfg.threads)
    for (int oi = 0; oi < (int)order.size(); ++oi) {
        int idx = order[oi];
        int li = idx / cfg.M;
        int rep = idx % cfg.M;
        ld lambda = cfg.lambdas[li];
        uint64_t seed = cfg.seed0 + (uint64_t)idx * 1000003ULL;

        vector<string> missing;
        for (const string& alg : cfg.algorithms) {
            string key = make_key(cfg.N, cfg.T, cfg.k, cfg.mu, cfg.xi,
                                  lambda, rep, seed, alg);
            if (!done.count(key)) missing.push_back(alg);
        }
        if (missing.empty()) continue;

        Params p;
        p.T = cfg.T;
        p.lambda = lambda;
        p.mu = cfg.mu;
        p.gamma = 1.0L / (ld)cfg.N;

        Graph G;
        try {
            G = Graph::random_regular(cfg.N, cfg.k,
                                      seed ^ 0x9e3779b97f4a7c15ULL);
        } catch (...) {
            continue;
        }
        mt19937_64 rng(seed);
        int true_seed = (int)(rng() % (uint64_t)cfg.N);
        Trajectory tr = simulate(G, p, rng, true_seed);
        Observation obs = snapshot(G, cfg.xi, rng, tr);
        int N_IR = 0;
        for (int i = 0; i < cfg.N; ++i)
            N_IR += (tr.stateT[i] == I || tr.stateT[i] == R);

        for (const string& alg : missing) {
            vld P_seed;
            bool conv = false;
            int iters_used = 0;
            ld residual = 0.0L;
            auto t0 = Clock::now();
            if (alg == "BP") {
                BPParams ap;
                ap.max_iters = cfg.iters;
                ap.tol = cfg.tol;
                ap.damping = cfg.damping;
                BPResult A = bp(G, p, obs, ap);
                P_seed = A.P_seed;
                conv = A.converged;
                iters_used = A.iters;
                residual = A.residual;
            } else if (alg == "GBP_OPT") {
                GBPRealOptParams go;
                go.max_iters = cfg.iters;
                go.tol = cfg.tol;
                go.damping = cfg.damping;
                go.check_support = false;
                GBPRealOptResult C = gbp_real_optimizado(G, p, obs, go);
                P_seed = C.P_seed;
                conv = C.converged;
                iters_used = C.iters;
                residual = C.residual;
            } else {
                GBPRealParams gp;
                gp.max_iters = cfg.iters;
                gp.tol = cfg.tol;
                gp.damping = cfg.damping;
                gp.check_support = false;
                GBPRealResult B = gbp_real(G, p, obs, gp);
                P_seed = B.P_seed;
                conv = B.converged;
                iters_used = B.iters;
                residual = B.residual;
            }
            double secs =
                std::chrono::duration<double>(Clock::now() - t0).count();

            int rk = rank0(P_seed, true_seed);
            ld nr = N_IR ? (ld)rk / (ld)N_IR : 0.0L;
            bool hit = top1(P_seed, true_seed);
            ld ptrue = P_seed[true_seed];

            ostringstream line;
            line << setprecision(17)
                 << cfg.N << "," << cfg.T << "," << cfg.k << ","
                 << fmt(cfg.mu) << "," << fmt(cfg.xi) << "," << fmt(lambda)
                 << "," << rep << "," << seed << "," << true_seed << ","
                 << N_IR << "," << alg << "," << rk << "," << fmt(nr) << ","
                 << (int)hit << "," << (int)conv << "," << iters_used << ","
                 << fmt(ptrue) << "," << secs;
            append_row(line.str());
            (void)residual;
        }
    }

    ld secs_total =
        std::chrono::duration<double>(Clock::now() - t_start).count();
    cout << "Listo. Nuevas tareas: " << completed_now
         << "  tiempo total de esta ejecucion: " << (double)secs_total << " s\n";
    return 0;
}
