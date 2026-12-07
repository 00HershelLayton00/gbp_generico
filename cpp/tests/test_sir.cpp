#include "sir.hpp"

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

#define CHECK_NEAR(a, b, tol, msg)                                           \
    do {                                                                     \
        ld _a = (a), _b = (b);                                               \
        if (fabsl(_a - _b) > (tol)) {                                        \
            cerr << "FAIL: " << msg << "  got " << (double)_a << " expected " \
                 << (double)_b << "  (" << __FILE__ << ":" << __LINE__       \
                 << ")\n";                                                   \
            ++g_fails;                                                       \
        }                                                                    \
    } while (0)

// ---- copias locales de las densidades para el test de fuerza bruta -------

static ld rec_pmf(ld mu, ll g, int T) {
    const ll GINF = T + 1;
    if (g == GINF) {
        if (mu <= 0) return 1.0L;
        if (mu >= 1) return 0.0L;
        return powl(1.0L - mu, (ld)(T + 1));
    }
    if (g < 0 || g > T) return 0.0L;
    if (mu <= 0) return 0.0L;
    if (mu >= 1) return (g == 0) ? 1.0L : 0.0L;
    return mu * powl(1.0L - mu, (ld)g);
}

static ld zeta_local(ll ti, ll gi, int o, int T) {
    const ll TINF = T + 1;
    if (o == UNKNOWN) return 1.0L;
    if (o == S) return (ti == TINF) ? 1.0L : 0.0L;
    if (ti == TINF) return 0.0L;
    ll rec = ti + gi;
    if (o == I) return (rec > T) ? 1.0L : 0.0L;
    if (o == R) return (rec <= T) ? 1.0L : 0.0L;
    return 1.0L;
}

// Peso por fuerza bruta para una red de 2 nodos (unica arista 0-1),
// sumando explicitamente sobre s01 y s10.
static ld brute_weight_2(const Params& p, const Observation& obs,
                         const vll& t, const vll& g) {
    const int T = p.T;
    const ll TINF = T + 1;
    const int u = 0, v = 1;
    (void)u;
    (void)v;
    ld Z = 0.0L;
    for (ll s01 = 0; s01 <= T + 1; ++s01) {
        for (ll s10 = 0; s10 <= T + 1; ++s10) {
            ld w = omega_trunc(s01, g[0], p.lambda, T) *
                   omega_trunc(s10, g[1], p.lambda, T);
            w *= (t[0] == 0 ? p.gamma : (1.0L - p.gamma));
            w *= (t[1] == 0 ? p.gamma : (1.0L - p.gamma));
            if (t[0] != TINF) w *= rec_pmf(p.mu, g[0], T);
            if (t[1] != TINF) w *= rec_pmf(p.mu, g[1], T);
            w *= zeta_local(t[0], g[0], obs.state[0], T);
            w *= zeta_local(t[1], g[1], obs.state[1], T);
            auto phi = [&](ll ti, ll tj, ll sji) -> ld {
                if (ti == 0) return 1.0L;
                if (ti == TINF) return (tj + sji >= (ll)T) ? 1.0L : 0.0L;
                return (ti == 1 + tj + sji) ? 1.0L : 0.0L;
            };
            w *= phi(t[0], t[1], s10);
            w *= phi(t[1], t[0], s01);
            Z += w;
        }
    }
    return Z;
}

// ---- tests ---------------------------------------------------------------

static void test_omega_normalized() {
    for (int T : {2, 3, 5}) {
        for (ld lam : {0.0L, 0.3L, 0.7L, 1.0L}) {
            for (ll g = 0; g <= T + 1; ++g) {
                ld s = 0.0L;
                for (ll x = 0; x <= T + 1; ++x)
                    s += omega_trunc(x, g, lam, T);
                CHECK_NEAR(s, 1.0L, 1e-12L,
                           "omega_trunc no suma 1 (T=" << T << ", g=" << g
                                                      << ", lam=" << (double)lam << ")");
            }
        }
    }
}

static void test_Z_vs_bruteforce_2nodes() {
    Params p;
    p.T = 3;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;
    Graph G = Graph::path(2);
    Observation obs{{UNKNOWN, UNKNOWN}};

    vector<vll> ts = {{0, 0}, {1, 2}, {2, 1}, {3, 3}, {4, 4}, {0, 2}, {2, 4}};
    vector<vll> gs = {{0, 0}, {1, 2}, {2, 1}, {3, 0}, {4, 4}, {0, 3}, {3, 4}};
    for (size_t k = 0; k < ts.size(); ++k) {
        ld a = weight_of_config(G, p, obs, ts[k], gs[k]);
        ld b = brute_weight_2(p, obs, ts[k], gs[k]);
        CHECK_NEAR(a, b, 1e-12L, "Z de configuracion != fuerza bruta en s");
    }
}

static void test_deterministic_limit() {
    Params p;
    p.T = 3;
    p.lambda = 1.0L;
    p.mu = 1.0L;
    p.gamma = 0.3L;
    Graph G = Graph::path(3);
    Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN}};

    Posterior post = exact_posterior(G, p, obs);
    // marginal exacta del modelo determinista, calculada a mano
    const int T = p.T;
    const ll TINF = T + 1;
    vector<vld> num(3, vld(T + 2, 0.0L));
    ld Z = 0.0L;
    vll t(3, 0);
    function<void(int)> rec = [&](int i) {
        if (i == 3) {
            ld w = 1.0L;
            for (int k = 0; k < 3; ++k) {
                w *= (t[k] == 0 ? p.gamma : (1.0L - p.gamma));
                if (w == 0.0L) return;
                ll mn = INF_TIME;
                for (int j : G.adj[k]) mn = min(mn, t[j]);
                if (t[k] == 0) {
                    // semilla: sin restriccion
                } else if (t[k] == TINF) {
                    if (!(mn >= (ll)T)) return;
                } else if (t[k] != 1 + mn) {
                    return;
                }
            }
            Z += w;
            for (int k = 0; k < 3; ++k) num[k][t[k]] += w;
            return;
        }
        for (ll x = 0; x <= T; ++x) { t[i] = x; rec(i + 1); }
        t[i] = TINF; rec(i + 1);
    };
    rec(0);
    CHECK(Z > 0.0L, "Z determinista deberia ser positivo");
    for (int i = 0; i < 3; ++i)
        for (ll tau = 0; tau <= T + 1; ++tau)
            CHECK_NEAR(post.P_t[i][tau], num[i][tau] / Z, 1e-12L,
                       "P_t no coincide con el limite determinista");
}

static void test_simulation_vs_exact() {
    Params p;
    p.T = 5;
    p.lambda = 0.5L;
    p.mu = 0.4L;
    p.gamma = 0.2L;
    Graph G = Graph::path(3);
    Observation obs{{UNKNOWN, UNKNOWN, UNKNOWN}};

    Posterior post = exact_posterior(G, p, obs);
    for (int i = 0; i < 3; ++i) {
        ld s = 0.0L;
        for (ll tau = 0; tau <= p.T + 1; ++tau) s += post.P_t[i][tau];
        CHECK_NEAR(s, 1.0L, 1e-12L, "P_t no suma 1");
        ld st = post.P_S[i] + post.P_I[i] + post.P_R[i];
        CHECK_NEAR(st, 1.0L, 1e-12L, "P(S)+P(I)+P(R) no suma 1");
    }

    const int M = 200000;
    mt19937_64 rng(12345);
    vvll cnt(3, vll(3, 0));
    vvll cnt_t(3, vll(p.T + 2, 0));
    for (int it = 0; it < M; ++it) {
        Trajectory tr = simulate(G, p, rng);
        for (int i = 0; i < 3; ++i) {
            cnt[i][tr.stateT[i]]++;
            if (tr.t[i] > (ll)p.T) cnt_t[i][p.T + 1]++;
            else cnt_t[i][tr.t[i]]++;
        }
    }
    const ld tol = 0.012L;
    for (int i = 0; i < 3; ++i) {
        CHECK_NEAR(post.P_S[i], (ld)cnt[i][S] / M, tol, "P(S) exacta vs simulada");
        CHECK_NEAR(post.P_I[i], (ld)cnt[i][I] / M, tol, "P(I) exacta vs simulada");
        CHECK_NEAR(post.P_R[i], (ld)cnt[i][R] / M, tol, "P(R) exacta vs simulada");
        for (ll tau = 0; tau <= p.T + 1; ++tau)
            CHECK_NEAR(post.P_t[i][tau], (ld)cnt_t[i][tau] / M, tol,
                       "P(t_i=tau) exacta vs simulada");
    }
}

static void test_conditioned_observation() {
    Params p;
    p.T = 4;
    p.lambda = 0.6L;
    p.mu = 0.5L;
    p.gamma = 0.15L;
    Graph G = Graph::path(4);
    mt19937_64 rng(777);
    Trajectory tr = simulate(G, p, rng);

    Observation obs{{(int)tr.stateT[0], (int)tr.stateT[1], (int)tr.stateT[2],
                     (int)tr.stateT[3]}};
    Posterior post = exact_posterior(G, p, obs);
    CHECK(post.logZ > -numeric_limits<ld>::infinity(),
          "posterior condicionada con Z>0");
    for (int i = 0; i < 4; ++i) {
        // la observacion es determinista: el estado posterior debe coincidir
        if (tr.stateT[i] == S) CHECK_NEAR(post.P_S[i], 1.0L, 1e-9L, "obs S");
        if (tr.stateT[i] == I) CHECK_NEAR(post.P_I[i], 1.0L, 1e-9L, "obs I");
        if (tr.stateT[i] == R) CHECK_NEAR(post.P_R[i], 1.0L, 1e-9L, "obs R");
    }
    // la semilla verdadera deberia tener probabilidad no despreciable
    int true_seed = -1;
    for (int i = 0; i < 4; ++i)
        if (tr.seed[i]) { true_seed = i; break; }
    if (true_seed >= 0)
        CHECK(post.P_seed[true_seed] > 0.0L,
              "la semilla verdadera debe ser compatible con la observacion");
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    test_omega_normalized();
    test_Z_vs_bruteforce_2nodes();
    test_deterministic_limit();
    test_simulation_vs_exact();
    test_conditioned_observation();

    if (g_fails == 0) {
        cout << "OK: todos los tests pasaron\n";
        return 0;
    }
    cerr << g_fails << " test(s) fallaron\n";
    return 1;
}
