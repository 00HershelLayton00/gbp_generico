#include "sir.hpp"

namespace sir {

// ---------------------------------------------------------------------------
// Parametros
// ---------------------------------------------------------------------------
ld Params::lam_of(int u, int v) const {
    if (!lam.empty()) return lam[u][v];
    return lambda;
}
ld Params::mu_of(int i) const {
    if (!mu_i.empty()) return mu_i[i];
    return mu;
}
ld Params::gamma_of(int i) const {
    if (!gamma_i.empty()) return gamma_i[i];
    return gamma;
}

// ---------------------------------------------------------------------------
// Distribuciones
// ---------------------------------------------------------------------------

// Densidad del retardo truncada a {0..T} U {>T}, con s=T+1 representando >T.
// omega(s|g) = lambda (1-lambda)^s  para s<=g,
// omega(>T|g) = (1-lambda)^{min(T+1, g+1)}.
ld omega_trunc(ll s, ll g, ld lambda, int T) {
    const ll GINF = T + 1;
    const ld q = 1.0L - lambda;
    if (s <= T) {
        if (lambda <= 0) return 0.0L;
        if (g != GINF && s > g) return 0.0L;
        if (lambda >= 1) return (s == 0) ? 1.0L : 0.0L;
        return lambda * powl(q, (ld)s);
    }
    // s == T+1  (retardo > T)
    if (lambda <= 0) return 1.0L; // nunca transmite
    if (lambda >= 1) return 0.0L; // transmite de inmediato con prob 1
    ll cap = (g > T) ? (T + 1) : (g + 1);
    return powl(q, (ld)cap);
}

// P(t_j + s >= m) con s ~ omega(.|g_j) truncada.
// Forma cerrada: (1-lambda)^{ min( max(0, m-t_j), cap ) }.
static ld A_delay(ll m, ll tj, ll gj, const Params& p, int T) {
    const ll TINF = T + 1;
    if (tj >= TINF) return 1.0L; // t_j > T no puede infectar antes de m
    ll theta = m - tj;
    if (theta <= 0) return 1.0L;
    ll cap = (gj > T) ? (T + 1) : (gj + 1);
    ll e = min(theta, cap);
    ld q = 1.0L - p.lambda;
    if (q <= 0) return (e == 0) ? 1.0L : 0.0L;
    return powl(q, (ld)e);
}

// P(g_i = g) para g in {0..T} U {>T}; g=T+1 representa g>T.
ld recovery_pmf(ld mu, ll g, int T) {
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

// Ley de observacion zeta_i(t_i, g_i, x_i^T).
ld observation_zeta(ll ti, ll gi, int o, int T) {
    const ll TINF = T + 1;
    if (o == UNKNOWN) return 1.0L;
    if (o == S) return (ti == TINF) ? 1.0L : 0.0L;
    if (ti == TINF) return 0.0L;
    ll rec = ti + gi; // gi puede ser TINF (GINF)
    if (o == I) return (rec > T) ? 1.0L : 0.0L;
    if (o == R) return (rec <= T) ? 1.0L : 0.0L;
    return 1.0L;
}

// Suma sobre los retardos entrantes a i que satisfacen la restriccion
// t_i = 1 + min_j(t_j + s_ji), o t_i > T si t_i=TINF.
static ld Z_i(int i, const vll& t, const vll& g, const Graph& G, const Params& p) {
    const int T = p.T;
    const ll TINF = T + 1;
    if (t[i] == 0) return 1.0L; // semilla: sin restriccion de activacion
    if (t[i] == TINF) {
        ld prod = 1.0L;
        for (int j : G.adj[i]) prod *= A_delay(T, t[j], g[j], p, T);
        return prod;
    }
    ll m = t[i] - 1;
    ld pa = 1.0L, pb = 1.0L;
    for (int j : G.adj[i]) {
        pa *= A_delay(m, t[j], g[j], p, T);
        pb *= A_delay(m + 1, t[j], g[j], p, T);
    }
    return pa - pb;
}

ld weight_of_config(const Graph& G, const Params& p, const Observation& obs,
                    const vll& t, const vll& g) {
    const int n = G.n, T = p.T;
    const ll TINF = T + 1;
    ld W = 1.0L;
    for (int i = 0; i < n; ++i) {
        // priori de semilla
        W *= (t[i] == 0) ? p.gamma_of(i) : (1.0L - p.gamma_of(i));
        if (W == 0.0L) return 0.0L;
        // priori de recuperacion (se marginaliza si el nodo no se infecta)
        if (t[i] != TINF) {
            W *= recovery_pmf(p.mu_of(i), g[i], T);
            if (W == 0.0L) return 0.0L;
        }
        // observacion
        W *= observation_zeta(t[i], g[i], obs.state[i], T);
        if (W == 0.0L) return 0.0L;
        // activacion
        W *= Z_i(i, t, g, G, p);
        if (W == 0.0L) return 0.0L;
    }
    return W;
}

// ---------------------------------------------------------------------------
// Enumeracion exacta
// ---------------------------------------------------------------------------
namespace {

struct Enumerator {
    const Graph& G;
    const Params& p;
    const Observation& obs;
    int n, T;
    ll TINF, GINF;
    vll t, g;
    ld Zsum = 0.0L;
    vector<vld> num_t, num_g;
    vector<vvld> num_tg;

    Enumerator(const Graph& G_, const Params& p_, const Observation& obs_)
        : G(G_), p(p_), obs(obs_), n(G_.n), T(p_.T),
          TINF(p_.T + 1), GINF(p_.T + 1) {
        t.assign(n, 0);
        g.assign(n, 0);
        num_t.assign(n, vld(T + 2, 0.0L));
        num_g.assign(n, vld(T + 2, 0.0L));
        num_tg.assign(n, vvld(T + 2, vld(T + 2, 0.0L)));
    }

    void dfs(int i) {
        if (i == n) {
            ld w = weight_of_config(G, p, obs, t, g);
            if (w != 0.0L) {
                Zsum += w;
                for (int k = 0; k < n; ++k) {
                    num_t[k][t[k]] += w;
                    num_tg[k][t[k]][g[k]] += w;
                    if (t[k] != TINF) num_g[k][g[k]] += w;
                }
            }
            return;
        }

        vector<ll> tv;
        if (obs.state[i] == S) {
            tv.push_back(TINF);
        } else if (obs.state[i] == I || obs.state[i] == R) {
            for (ll x = 0; x <= T; ++x) tv.push_back(x);
        } else {
            for (ll x = 0; x <= T; ++x) tv.push_back(x);
            tv.push_back(TINF);
        }

        for (ll ti : tv) {
            t[i] = ti;
            if (ti == TINF) {
                g[i] = GINF;
                dfs(i + 1);
                continue;
            }
            vector<ll> gv;
            if (obs.state[i] == I) {
                for (ll gi = max<ll>(0, (ll)T - ti + 1); gi <= T; ++gi)
                    gv.push_back(gi);
                gv.push_back(GINF);
            } else if (obs.state[i] == R) {
                ll hi = (ll)T - ti;
                for (ll gi = 0; gi <= hi; ++gi) gv.push_back(gi);
            } else {
                for (ll gi = 0; gi <= T; ++gi) gv.push_back(gi);
                gv.push_back(GINF);
            }
            for (ll gi : gv) {
                g[i] = gi;
                dfs(i + 1);
            }
        }
    }
};

} // namespace

Posterior exact_posterior(const Graph& G, const Params& p, const Observation& obs) {
    Posterior r;
    const int n = G.n, T = p.T;
    r.P_t.assign(n, vld(T + 2, 0.0L));
    r.P_g.assign(n, vld(T + 2, 0.0L));
    r.P_tg.assign(n, vvld(T + 2, vld(T + 2, 0.0L)));
    r.P_seed.assign(n, 0.0L);
    r.P_S.assign(n, 0.0L);
    r.P_I.assign(n, 0.0L);
    r.P_R.assign(n, 0.0L);

    Enumerator e(G, p, obs);
    e.dfs(0);
    if (e.Zsum <= 0.0L) {
        r.logZ = -numeric_limits<ld>::infinity();
        return r;
    }
    r.logZ = logl(e.Zsum);
    const ld Z = e.Zsum;
    for (int i = 0; i < n; ++i) {
        ld mg = 0.0L;
        for (ll gi = 0; gi <= T + 1; ++gi) mg += e.num_g[i][gi];
        for (ll ti = 0; ti <= T + 1; ++ti) {
            r.P_t[i][ti] = e.num_t[i][ti] / Z;
            for (ll gi = 0; gi <= T + 1; ++gi)
                r.P_tg[i][ti][gi] = e.num_tg[i][ti][gi] / Z;
        }
        if (mg > 0.0L)
            for (ll gi = 0; gi <= T + 1; ++gi)
                r.P_g[i][gi] = e.num_g[i][gi] / mg;
        r.P_seed[i] = r.P_t[i][0];
        r.P_S[i] = r.P_t[i][T + 1];
        for (ll ti = 0; ti <= T; ++ti)
            for (ll gi = 0; gi <= T + 1; ++gi) {
                if (ti + gi > (ll)T) r.P_I[i] += r.P_tg[i][ti][gi];
                else r.P_R[i] += r.P_tg[i][ti][gi];
            }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Simulacion exacta basada en retardos
// ---------------------------------------------------------------------------
namespace {

ll draw_geom(ld p, mt19937_64& rng) {
    if (p <= 0.0L) return INF_TIME; // nunca
    if (p >= 1.0L) return 0;
    uniform_real_distribution<ld> U(0.0L, 1.0L);
    ld u = U(rng);
    if (u <= 0.0L) return INF_TIME;
    ld v = logl(u) / logl(1.0L - p);
    if (v < 0.0L) v = 0.0L;
    if (v > 1e18L) return INF_TIME;
    return (ll)floorl(v);
}

ll draw_delay(ld lambda, ll g, mt19937_64& rng) {
    if (lambda <= 0.0L) return INF_TIME; // no transmite nunca
    if (lambda >= 1.0L) return 0;        // transmite de inmediato
    ll s = draw_geom(lambda, rng);
    if (g != INF_TIME && s > g) return INF_TIME;
    return s;
}

} // namespace

Trajectory simulate(const Graph& G, const Params& p, mt19937_64& rng,
                    int forced_seed) {
    const int n = G.n, T = p.T;
    Trajectory tr;
    tr.t.assign(n, INF_TIME);
    tr.g.assign(n, INF_TIME);
    tr.seed.assign(n, 0);
    tr.stateT.assign(n, S);
    tr.s.assign(n, vll(n, INF_TIME));

    // 1) semillas iniciales
    uniform_real_distribution<ld> U(0.0L, 1.0L);
    for (int i = 0; i < n; ++i) {
        bool is_seed = (forced_seed >= 0) ? (i == forced_seed)
                                          : (U(rng) < p.gamma_of(i));
        if (is_seed) {
            tr.seed[i] = 1;
            tr.t[i] = 0;
        }
    }

    // 2) duraciones de recuperacion
    for (int i = 0; i < n; ++i) tr.g[i] = draw_geom(p.mu_of(i), rng);

    // 3) retardos de transmision por arista dirigida
    for (auto [u, v] : G.edges) {
        tr.s[u][v] = draw_delay(p.lam_of(u, v), tr.g[u], rng);
        tr.s[v][u] = draw_delay(p.lam_of(v, u), tr.g[v], rng);
    }

    // 4) tiempos de infeccion = camino minimo desde las semillas
    using P = pair<ll, int>;
    priority_queue<P, vector<P>, greater<P>> pq;
    for (int i = 0; i < n; ++i)
        if (tr.seed[i]) pq.push({0, i});

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d != tr.t[u]) continue;
        if (d >= INF_TIME / 2) continue;
        for (int v : G.adj[u]) {
            ll s = tr.s[u][v];
            if (s >= INF_TIME / 2) continue;
            ll nd = d + s + 1;
            if (nd >= INF_TIME) continue;
            if (nd < tr.t[v]) {
                tr.t[v] = nd;
                pq.push({nd, v});
            }
        }
    }

    // 5) estados observados en T
    for (int i = 0; i < n; ++i) {
        if (tr.t[i] > T) {
            tr.stateT[i] = S;
        } else if (tr.g[i] >= INF_TIME / 2) {
            tr.stateT[i] = I;
        } else if (tr.t[i] + tr.g[i] <= T) {
            tr.stateT[i] = R;
        } else {
            tr.stateT[i] = I;
        }
    }
    return tr;
}

} // namespace sir
