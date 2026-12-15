#include "sir_gbp_real.hpp"

// GBP/PTC "real": mensajes de 6 componentes sobre B_ij, sin cambio de variables.
// Convencion de indices del bloque para la arista dirigida e = u -> v:
//   B_uv = (t_u, t_v, g_u, g_v, s_uv, s_vu).
// El mensaje H[e] = m_{R_u -> B_uv} se guarda con esa misma convencion.

namespace sir {
namespace {

void normalize(vld& v) {
    ld s = 0.0L;
    for (ld x : v) s += x;
    if (!(s > 0.0L) || !std::isfinite((double)s)) {
        ld u = 1.0L / (ld)v.size();
        for (ld& x : v) x = u;
        return;
    }
    for (ld& x : v) x /= s;
}

} // namespace

struct GBPRealEngine {
    const Graph& G;
    const Params& p;
    const Observation& obs;
    int n, m, T, NA, NB, NC, AINF;
    int D6;

    vector<int> from, to, rev;
    vector<vector<int>> inc;
    vector<ld> base_tab;   // n * NA * NC
    vector<vld> Om;        // 2m * (NB * NC)

    GBPRealEngine(const Graph& G_, const Params& p_, const Observation& obs_)
        : G(G_), p(p_), obs(obs_), n(G_.n), m(G_.m()), T(p_.T) {
        NA = NB = NC = T + 2;
        AINF = T + 1;
        D6 = NA * NA * NC * NC * NB * NB;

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

        // Factor unario del nodo i: gamma_i(t_i) * G_i(g_i) * zeta_i.
        // Para t_i = AINF se marginaliza g_i (de ahi el /NC), igual que en BP.
        base_tab.assign((size_t)n * NA * NC, 0.0L);
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < NA; ++a)
                for (int c = 0; c < NC; ++c) {
                    ld b;
                    if (a == 0)
                        b = p.gamma_of(i) * recovery_pmf(p.mu_of(i), c, T) *
                            observation_zeta(0, c, obs.state[i], T);
                    else if (a == AINF)
                        b = (1.0L - p.gamma_of(i)) *
                            observation_zeta(AINF, c, obs.state[i], T) /
                            (ld)NC;
                    else
                        b = (1.0L - p.gamma_of(i)) *
                            recovery_pmf(p.mu_of(i), c, T) *
                            observation_zeta(a, c, obs.state[i], T);
                    base_tab[((size_t)i * NA + a) * NC + c] = b;
                }

        // omega dirigido: Om[e][s*NC+g] = omega_{e}(s | g).
        Om.assign(2 * m, vld((size_t)NB * NC, 0.0L));
        for (int e = 0; e < 2 * m; ++e) {
            int u = from[e], v = to[e];
            for (int s = 0; s < NB; ++s)
                for (int g = 0; g < NC; ++g)
                    Om[e][(size_t)s * NC + g] =
                        omega_trunc(s, g, p.lam_of(u, v), T);
        }
    }

    int idx6(int a, int b, int c, int d, int e, int f) const {
        return ((((a * NA + b) * NC + c) * NC + d) * NB + e) * NB + f;
    }
    ld base(int i, int a, int c) const {
        return base_tab[((size_t)i * NA + a) * NC + c];
    }
    ld om(int e, int s, int g) const { return Om[e][(size_t)s * NC + g]; }

    // Llegada truncada: a = t + s, con AINF representando > T (o infinito).
    int arrv(int t, int s) const {
        if (t == AINF || s == AINF) return AINF;
        int a = t + s;
        return (a >= AINF) ? AINF : a;
    }

    // Para el nodo u y (t_u=a, g_u=c), integra cada bloque vecino k sobre
    // (t_k, g_k, s_uk, s_ku), agrupando por la llegada a_k = t_k + s_ku:
    //   S[k] = suma total
    //   A[k] = suma con a_k >= umbral_A
    //   B[k] = suma con a_k >= umbral_A + 1
    // Los umbrales dependen del regimen de a (ver h_step/beliefs).
    void sums_for(int u, int a, int c, const vector<vld>& H, vector<ld>& S,
                  vector<ld>& A, vector<ld>& B) const {
        const int d = (int)inc[u].size();
        S.assign(d, 0.0L);
        A.assign(d, 0.0L);
        B.assign(d, 0.0L);

        for (int ki = 0; ki < d; ++ki) {
            const int ei = inc[u][ki];
            const int re = rev[ei];
            const vld& Hr = H[re];

            vld mv(NB, 0.0L);
            for (int tk = 0; tk < NA; ++tk)
                for (int gk = 0; gk < NC; ++gk)
                    for (int sku = 0; sku < NB; ++sku) {
                        const int av = arrv(tk, sku);
                        const ld om2 = om(re, sku, gk); // Omega_{k->u}
                        if (om2 == 0.0L) continue;
                        const int bidx = idx6(tk, a, gk, c, sku, 0);
                        ld inner = 0.0L;
                        for (int suk = 0; suk < NB; ++suk) {
                            const ld om1 = om(ei, suk, c); // Omega_{u->k}
                            if (om1 == 0.0L) continue;
                            const ld hv = Hr[bidx + suk];
                            if (hv != 0.0L) inner += om1 * hv;
                        }
                        if (inner != 0.0L) mv[av] += om2 * inner;
                    }

            if (a == 0) {
                ld s = 0.0L;
                for (int x = 0; x < NB; ++x) s += mv[x];
                S[ki] = s;
            } else if (a == AINF) {
                ld s = 0.0L;
                for (int x = T; x < NB; ++x) s += mv[x];
                A[ki] = s;
            } else {
                const int mm = a - 1;
                ld sa = 0.0L, sb = 0.0L;
                for (int x = 0; x < NB; ++x) {
                    if (x >= mm) sa += mv[x];
                    if (x >= mm + 1) sb += mv[x];
                }
                A[ki] = sa;
                B[ki] = sb;
            }
        }
    }

    // Hnew[e] = m_{R_u -> B_uv}, con e = u -> v.
    void h_step(const vector<vld>& H, vector<vld>& Hnew) const {
        Hnew.assign(2 * m, vld(D6, 0.0L));

        for (int u = 0; u < n; ++u) {
            const int d = (int)inc[u].size();
            if (d == 0) continue;

            for (int a = 0; a < NA; ++a) {
                for (int c = 0; c < NC; ++c) {
                    const ld b0 = base(u, a, c);
                    if (b0 == 0.0L) continue;

                    vector<ld> S, A, B;
                    sums_for(u, a, c, H, S, A, B);

                    vector<ld> preS(d + 1, 1.0L), sufS(d + 1, 1.0L);
                    vector<ld> preA(d + 1, 1.0L), sufA(d + 1, 1.0L);
                    vector<ld> preB(d + 1, 1.0L), sufB(d + 1, 1.0L);
                    for (int ki = 0; ki < d; ++ki) {
                        preS[ki + 1] = preS[ki] * S[ki];
                        preA[ki + 1] = preA[ki] * A[ki];
                        preB[ki + 1] = preB[ki] * B[ki];
                    }
                    for (int ki = d - 1; ki >= 0; --ki) {
                        sufS[ki] = sufS[ki + 1] * S[ki];
                        sufA[ki] = sufA[ki + 1] * A[ki];
                        sufB[ki] = sufB[ki + 1] * B[ki];
                    }

                    for (int t = 0; t < d; ++t) {
                        const ld prodS = preS[t] * sufS[t + 1];
                        const ld prodA = preA[t] * sufA[t + 1];
                        const ld prodB = preB[t] * sufB[t + 1];
                        const int eo = inc[u][t];
                        vld& O = Hnew[eo];

                        for (int tv = 0; tv < NA; ++tv)
                            for (int gv = 0; gv < NC; ++gv)
                                for (int es = 0; es < NB; ++es)
                                    for (int fs = 0; fs < NB; ++fs) {
                                        const int av = arrv(tv, fs);
                                        ld val;
                                        if (a == 0) {
                                            val = prodS;
                                        } else if (a == AINF) {
                                            val = (av >= T) ? prodA : 0.0L;
                                        } else {
                                            const int mm = a - 1;
                                            if (av < mm)
                                                val = 0.0L;
                                            else if (av == mm)
                                                val = prodA;
                                            else
                                                val = prodA - prodB;
                                        }
                                        O[idx6(a, tv, c, gv, es, fs)] =
                                            b0 * val;
                                    }
                    }
                }
            }

            for (int eo : inc[u]) normalize(Hnew[eo]);
        }
    }

    // Marginales de nodo a partir de las creencias b_{R_i}.
    void beliefs(const vector<vld>& H, GBPRealResult& res) const {
        res.P_t.assign(n, vld(NA, 0.0L));
        res.P_seed.assign(n, 0.0L);
        res.P_S.assign(n, 0.0L);
        res.P_I.assign(n, 0.0L);
        res.P_R.assign(n, 0.0L);

        for (int u = 0; u < n; ++u) {
            const int d = (int)inc[u].size();
            if (d == 0) {
                const ld gam = p.gamma_of(u);
                res.P_t[u][0] = gam;
                res.P_t[u][AINF] = 1.0L - gam;
                res.P_seed[u] = gam;
                res.P_S[u] = 1.0L - gam;
                const ld gt = recovery_pmf(p.mu_of(u), AINF, T);
                res.P_I[u] = gam * gt;
                res.P_R[u] = gam * (1.0L - gt);
                continue;
            }

            vld praw((size_t)NA * NC, 0.0L);
            ld Z = 0.0L;
            for (int a = 0; a < NA; ++a)
                for (int c = 0; c < NC; ++c) {
                    const ld b0 = base(u, a, c);
                    if (b0 == 0.0L) continue;
                    vector<ld> S, A, B;
                    sums_for(u, a, c, H, S, A, B);

                    ld sum;
                    if (a == 0) {
                        sum = 1.0L;
                        for (int ki = 0; ki < d; ++ki) sum *= S[ki];
                    } else if (a == AINF) {
                        sum = 1.0L;
                        for (int ki = 0; ki < d; ++ki) sum *= A[ki];
                    } else {
                        ld pa = 1.0L, pb = 1.0L;
                        for (int ki = 0; ki < d; ++ki) {
                            pa *= A[ki];
                            pb *= B[ki];
                        }
                        sum = pa - pb;
                    }
                    const ld v = b0 * sum;
                    praw[(size_t)a * NC + c] = v;
                    Z += v;
                }
            if (!(Z > 0.0L)) continue;
            for (ld& v : praw) v /= Z;

            for (int a = 0; a < NA; ++a) {
                ld pa = 0.0L;
                for (int c = 0; c < NC; ++c) pa += praw[(size_t)a * NC + c];
                res.P_t[u][a] = pa;
            }
            res.P_seed[u] = res.P_t[u][0];
            res.P_S[u] = res.P_t[u][AINF];
            ld pi = 0.0L, pr = 0.0L;
            for (int a = 0; a <= T; ++a)
                for (int c = 0; c < NC; ++c) {
                    const ld v = praw[(size_t)a * NC + c];
                    if ((ll)a + c > (ll)T)
                        pi += v;
                    else
                        pr += v;
                }
            res.P_I[u] = pi;
            res.P_R[u] = pr;
        }
    }

    // Comprueba que H[e] es constante sobre las fibras de
    // (t_u, g_u, llegada desde v). Devuelve la maxima desviacion relativa.
    ld support_dev(const vector<vld>& H) const {
        ld worst = 0.0L;
        const int G = NA * NA * NC;
        for (int e = 0; e < 2 * m; ++e) {
            const vld& He = H[e];
            vector<ld> sum(G, 0.0L);
            vector<int> cnt(G, 0);

            for (int a = 0; a < NA; ++a)
                for (int tv = 0; tv < NA; ++tv)
                    for (int c = 0; c < NC; ++c)
                        for (int gv = 0; gv < NC; ++gv)
                            for (int es = 0; es < NB; ++es)
                                for (int fs = 0; fs < NB; ++fs) {
                                    const int av = arrv(tv, fs);
                                    const int key = (a * NA + av) * NC + c;
                                    sum[key] += He[idx6(a, tv, c, gv, es, fs)];
                                    cnt[key]++;
                                }

            for (int k = 0; k < G; ++k) {
                if (cnt[k] == 0) continue;
                const ld mean = sum[k] / (ld)cnt[k];
                if (fabsl(mean) < 1e-30L) continue;
                for (int a = 0; a < NA; ++a)
                    for (int tv = 0; tv < NA; ++tv)
                        for (int c = 0; c < NC; ++c)
                            for (int gv = 0; gv < NC; ++gv)
                                for (int es = 0; es < NB; ++es)
                                    for (int fs = 0; fs < NB; ++fs) {
                                        const int av = arrv(tv, fs);
                                        if (((a * NA + av) * NC + c) != k)
                                            continue;
                                        const ld dev =
                                            fabsl(He[idx6(a, tv, c, gv, es,
                                                          fs)] -
                                                  mean) /
                                            max(fabsl(mean), 1e-30L);
                                        if (dev > worst) worst = dev;
                                    }
            }
        }
        return worst;
    }
};

GBPRealResult gbp_real(const Graph& G, const Params& p, const Observation& obs,
                       const GBPRealParams& gp) {
    GBPRealEngine eng(G, p, obs);
    const int E2 = 2 * eng.m;
    const int D6 = eng.D6;

    vector<vld> H(E2, vld(D6, 1.0L / (ld)D6));
    vector<vld> Hnew;

    GBPRealResult res;
    for (int it = 1; it <= gp.max_iters; ++it) {
        eng.h_step(H, Hnew);

        ld diff = 0.0L;
        for (int e = 0; e < E2; ++e) {
            for (int x = 0; x < D6; ++x) {
                const ld val =
                    gp.damping * H[e][x] + (1.0L - gp.damping) * Hnew[e][x];
                diff = max(diff, fabsl(val - H[e][x]));
                H[e][x] = val;
            }
            normalize(H[e]);
        }

        res.iters = it;
        res.residual = diff;
        if (diff < gp.tol) {
            res.converged = true;
            break;
        }
    }

    eng.beliefs(H, res);

    if (gp.check_support) {
        res.support_max_dev = eng.support_dev(H);
        res.support_ok = res.support_max_dev < 1e-8L;
    }
    return res;
}

} // namespace sir
