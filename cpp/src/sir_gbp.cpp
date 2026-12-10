#include "sir_gbp.hpp"

// Transcripcion parent-to-child de las ecuaciones R1 del modelo efectivo de
// Altarelli, con variables de arista dirigida z_e=(t_i,t'_i,g_i) y
// H = m_{R_i -> R_ij},  M = m_{R_ij -> R_i}.
//
// En el nivel R1 estas ecuaciones coinciden con BP sobre el factor graph dual
// (Proposicion de igualdad en R1); de hecho este fichero reproduce el mismo
// mapa de actualizacion que sir_bp.cpp, por lo que los valores deben coincidir
// exactamente. No es una implementacion separada de GBP con bloques B_ij
// explicitos (factores Omega y conteo de Kikuchi c=+-1): para eso los mensajes
// tendrian 6 componentes (t_i,t_j,g_i,g_j,s_ij,s_ji). La convencion de
// componentes y la transposicion son las mismas que en sir_bp.cpp.

namespace sir {
namespace {

void normalize(vld& v) {
    ld s = 0.0L;
    for (ld x : v) s += x;
    if (s <= 0.0L) {
        ld u = 1.0L / (ld)v.size();
        for (ld& x : v) x = u;
        return;
    }
    for (ld& x : v) x /= s;
}

// PTC sobre regiones R_i (nodo) y B_ij (arista), con s y g explicitos.
// H_{i->j}(t_i, b_{j->i}, g_i) = m_{R_i -> B_ij}
// M_{i->j}(t_i, b_{j->i}, g_i) = m_{B_ij -> R_i}  (marginalizado sobre el bloque)
struct GBPEngine {
    const Graph& G;
    const Params& p;
    const Observation& obs;
    int n, m, T, NA, NB, NC, D;
    ll AINF;

    vector<int> from, to, rev;
    vector<vector<int>> inc;
    vector<ld> Wtab;          // W(a,b,c) precalculado
    vector<vld> base_tab;     // base_i(a,c) precalculado

    GBPEngine(const Graph& G_, const Params& p_, const Observation& obs_)
        : G(G_), p(p_), obs(obs_), n(G_.n), m(G_.m()), T(p_.T) {
        NA = NB = NC = T + 2;
        D = NA * NB * NC;
        AINF = T + 1;
        from.assign(2 * m, 0);
        to.assign(2 * m, 0);
        rev.assign(2 * m, 0);
        inc.assign(n, {});
        for (int e = 0; e < m; ++e) {
            int u = G.edges[e].first, v = G.edges[e].second;
            int e1 = 2 * e, e2 = 2 * e + 1;
            from[e1] = u; to[e1] = v;
            from[e2] = v; to[e2] = u;
            rev[e1] = e2; rev[e2] = e1;
            inc[u].push_back(e1);
            inc[v].push_back(e2);
        }

        Wtab.assign(NA * NB * NC, 0.0L);
        for (int a = 0; a < NA; ++a)
            for (int b = 0; b < NB; ++b)
                for (int c = 0; c < NC; ++c)
                    Wtab[idx(a, b, c)] = W(a, b, c);

        base_tab.assign(n, vld(NA * NC, 0.0L));
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < NA; ++a)
                for (int c = 0; c < NC; ++c) {
                    ld v;
                    if (a == 0)
                        v = p.gamma_of(i) * recovery_pmf(p.mu_of(i), c, T) *
                            observation_zeta(0, c, obs.state[i], T);
                    else if (a == AINF)
                        v = (1.0L - p.gamma_of(i)) *
                            observation_zeta(AINF, c, obs.state[i], T) / (ld)NC;
                    else
                        v = (1.0L - p.gamma_of(i)) *
                            recovery_pmf(p.mu_of(i), c, T) *
                            observation_zeta(a, c, obs.state[i], T);
                    base_tab[i][a * NC + c] = v;
                }
    }

    int idx(int a, int b, int c) const { return (a * NB + b) * NC + c; }

    // omega_{u->v}(b - t_u | g_u): a=t_u, b=tiempo de llegada, g=g_u.
    ld W(int a, int b, int g) const {
        const ld lam = p.lambda;
        if (a == AINF) return (b == AINF) ? 1.0L : 0.0L;
        if (b == AINF) {
            ll cap = (g > T) ? (T + 1) : (g + 1);
            ll e = min((ll)(T - a + 1), cap);
            if (e < 0) e = 0;
            ld q = 1.0L - lam;
            if (q <= 0.0L) return (e == 0) ? 1.0L : 0.0L;
            return powl(q, (ld)e);
        }
        if (b < a) return 0.0L;
        ll s = b - a;
        if (g <= T && s > g) return 0.0L;
        if (lam <= 0.0L) return 0.0L;
        if (lam >= 1.0L) return (s == 0) ? 1.0L : 0.0L;
        return lam * powl(1.0L - lam, (ld)s);
    }

    ld base(int i, int a, int c) const { return base_tab[i][a * NC + c]; }

    // M[e] = m_{B_uv -> R_u}, calculado a partir de H[rev[e]].
    void M_step(const vector<vld>& H, vector<vld>& M) const {
        M.assign(2 * m, vld(D, 0.0L));
        for (int e = 0; e < 2 * m; ++e) {
            int r = rev[e];
            // G[buw][b] = sum_{tw,gw} omega_{w->u}(b-tw|gw) H[r](tw,buw,gw)
            vector<vld> G(NB, vld(NB, 0.0L));
            for (int buw = 0; buw < NB; ++buw)
                for (int b = 0; b < NB; ++b) {
                    ld s = 0.0L;
                    for (int tw = 0; tw < NA; ++tw)
                        for (int gw = 0; gw < NC; ++gw) {
                            ld w2 = Wtab[idx(tw, b, gw)];
                            if (w2 != 0.0L)
                                s += w2 * H[r][idx(tw, buw, gw)];
                        }
                    G[buw][b] = s;
                }
            vld& out = M[e];
            for (int a = 0; a < NA; ++a)
                for (int c = 0; c < NC; ++c)
                    for (int b = 0; b < NB; ++b) {
                        ld s = 0.0L;
                        for (int buw = 0; buw < NB; ++buw) {
                            ld w1 = Wtab[idx(a, buw, c)]; // omega_{u->w}
                            if (w1 != 0.0L) s += w1 * G[buw][b];
                        }
                        out[idx(a, b, c)] = s;
                    }
            normalize(out);
        }
    }

    // H[e] = m_{R_u -> B_uv}, calculado a partir de las M de R_u.
    void H_step(const vector<vld>& M, vector<vld>& H) const {
        H.assign(2 * m, vld(D, 0.0L));
        for (int i = 0; i < n; ++i) {
            const auto& incs = inc[i];
            int d = (int)incs.size();
            if (d == 0) continue;

            for (int a = 0; a < NA; ++a) {
                for (int c = 0; c < NC; ++c) {
                    ld bs = base(i, a, c);
                    if (bs == 0.0L) continue;

                    vector<ld> S(d, 0.0L), A(d, 0.0L), B(d, 0.0L);
                    for (int k = 0; k < d; ++k) {
                        const vld& v = M[incs[k]];
                        ld s = 0.0L, aa = 0.0L, bb = 0.0L;
                        for (int b = 0; b < NB; ++b) {
                            ld val = v[idx(a, b, c)];
                            s += val;
                            if (a == 0) {
                                // semilla
                            } else if (a == AINF) {
                                if (b >= T) aa += val;
                            } else {
                                int mm = a - 1;
                                if (b >= mm) aa += val;
                                if (b >= mm + 1) bb += val;
                            }
                        }
                        S[k] = s; A[k] = aa; B[k] = bb;
                    }

                    vector<ld> preS(d + 1, 1.0L), sufS(d + 1, 1.0L);
                    vector<ld> preA(d + 1, 1.0L), sufA(d + 1, 1.0L);
                    vector<ld> preB(d + 1, 1.0L), sufB(d + 1, 1.0L);
                    for (int k = 0; k < d; ++k) {
                        preS[k + 1] = preS[k] * S[k];
                        preA[k + 1] = preA[k] * A[k];
                        preB[k + 1] = preB[k] * B[k];
                    }
                    for (int k = d - 1; k >= 0; --k) {
                        sufS[k] = sufS[k + 1] * S[k];
                        sufA[k] = sufA[k + 1] * A[k];
                        sufB[k] = sufB[k + 1] * B[k];
                    }

                    for (int t = 0; t < d; ++t) {
                        ld prodS = preS[t] * sufS[t + 1];
                        ld prodA = preA[t] * sufA[t + 1];
                        ld prodB = preB[t] * sufB[t + 1];
                        vld& o = H[incs[t]];
                        for (int b = 0; b < NB; ++b) {
                            ld val;
                            if (a == 0) {
                                val = prodS;
                            } else if (a == AINF) {
                                val = (b >= T) ? prodA : 0.0L;
                            } else {
                                int mm = a - 1;
                                if (b < mm) val = 0.0L;
                                else if (b == mm) val = prodA;
                                else val = prodA - prodB;
                            }
                            o[idx(a, b, c)] = bs * val;
                        }
                    }
                }
            }
            for (int e : incs) normalize(H[e]);
        }
    }
};

} // namespace

GBPResult gbp(const Graph& G, const Params& p, const Observation& obs,
              const GBPParams& gp) {
    GBPEngine eng(G, p, obs);
    const int E2 = 2 * eng.m;
    const int D = eng.D;
    const int n = G.n;
    const int T = p.T;
    const int NA = eng.NA, NB = eng.NB, NC = eng.NC;
    const ll AINF = eng.AINF;

    vector<vld> H(E2, vld(D, 1.0L / D));
    vector<vld> M(E2, vld(D, 1.0L / D));
    vector<vld> Hnew, Mnew;

    GBPResult res;
    for (int it = 1; it <= gp.max_iters; ++it) {
        eng.H_step(M, Hnew);
        ld diff = 0.0L;
        for (int e = 0; e < E2; ++e) {
            for (int x = 0; x < D; ++x) {
                ld val = gp.damping * H[e][x] + (1.0L - gp.damping) * Hnew[e][x];
                diff = max(diff, fabsl(val - H[e][x]));
                H[e][x] = val;
            }
            normalize(H[e]);
        }
        eng.M_step(H, Mnew);
        for (int e = 0; e < E2; ++e) {
            for (int x = 0; x < D; ++x) {
                ld val = gp.damping * M[e][x] + (1.0L - gp.damping) * Mnew[e][x];
                diff = max(diff, fabsl(val - M[e][x]));
                M[e][x] = val;
            }
            normalize(M[e]);
        }
        res.iters = it;
        res.residual = diff;
        if (diff < gp.tol) {
            res.converged = true;
            break;
        }
    }

    res.P_t.assign(n, vld(NA, 0.0L));
    res.P_seed.assign(n, 0.0L);
    res.P_S.assign(n, 0.0L);
    res.P_I.assign(n, 0.0L);
    res.P_R.assign(n, 0.0L);

    for (int i = 0; i < n; ++i) {
        if (eng.inc[i].empty()) {
            ld gam = p.gamma_of(i);
            res.P_t[i][0] = gam;
            res.P_t[i][AINF] = 1.0L - gam;
            res.P_seed[i] = gam;
            res.P_S[i] = 1.0L - gam;
            ld gt = recovery_pmf(p.mu_of(i), AINF, T);
            res.P_I[i] = gam * gt;
            res.P_R[i] = gam * (1.0L - gt);
            continue;
        }
        int e = eng.inc[i][0];
        vld bel(D, 0.0L);
        ld Zb = 0.0L;
        for (int x = 0; x < D; ++x) {
            bel[x] = H[e][x] * M[e][x];
            Zb += bel[x];
        }
        if (Zb <= 0.0L) continue;
        for (int x = 0; x < D; ++x) bel[x] /= Zb;

        for (int a = 0; a < NA; ++a) {
            ld pa = 0.0L;
            for (int b = 0; b < NB; ++b)
                for (int c = 0; c < NC; ++c)
                    pa += bel[eng.idx(a, b, c)];
            res.P_t[i][a] = pa;
        }
        res.P_seed[i] = res.P_t[i][0];
        res.P_S[i] = res.P_t[i][AINF];
        ld pi = 0.0L, pr = 0.0L;
        for (int a = 0; a <= T; ++a)
            for (int b = 0; b < NB; ++b)
                for (int c = 0; c < NC; ++c) {
                    ld v = bel[eng.idx(a, b, c)];
                    if ((ll)a + c > (ll)T) pi += v;
                    else pr += v;
                }
        res.P_I[i] = pi;
        res.P_R[i] = pr;
    }
    return res;
}

} // namespace sir
