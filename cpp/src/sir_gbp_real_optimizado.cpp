#include "sir_gbp_real_optimizado.hpp"

// GBP/PTC "real" optimizado. Se mantienen las regiones originales
// R_i y B_ij y los factores Omega_{ij}; los mensajes H_{i->j} de seis
// componentes se representan en forma compacta usando el lema de soporte:
//   H_{i->j}(x_{B_ij}) = h_{i->j}(t_i, a_{j->i}, g_i)
// con a_{j->i} = t_j + s_ji. Ademas, como funcion de a_{j->i}, h es escalonada.
//
// Convencion de indices para la arista dirigida e = u -> v:
//   B_uv = (t_u, t_v, g_u, g_v, s_uv, s_vu).
// El mensaje H[e] = m_{R_u -> B_uv}. El argumento de llegada del mensaje es
// b = a_{v->u} = t_v + s_vu (llegada a u desde v).

namespace sir {
namespace {

ll arrv_opt(ll t, ll s, ll ainf) {
    if (t == ainf || s == ainf) return ainf;
    ll a = t + s;
    return (a >= ainf) ? ainf : a;
}

} // namespace

struct GBPRealOptEngine {
    const Graph& G;
    const Params& p;
    const Observation& obs;
    int n, m, T, Q, AINF, D2;
    ll NA, NB, NC, AINF_LL;

    vector<int> from, to, rev;
    vector<vector<int>> inc;
    vector<ld> base_tab; // n * Q * Q, indexado (i,a,c)

    struct EdgeKernel {
        vld K;    // Q*Q*Q: K(a,c,b)
        vld tail; // Q*Q*Q: tail(t,g,m) = sum_{b>=m} K(t,g,b)
    };
    vector<EdgeKernel> ker;

    // Mensaje compacto. Convencion:
    //   h0[c]            : t_u = 0, cualquier llegada b
    //   hI[c]            : t_u = AINF, b >= T
    //   hE[a*Q+c]        : 1<=a<=T, b = a-1
    //   hG[a*Q+c]        : 1<=a<=T, b >= a
    // El resto de valores (b < a-1 para finito, b < T para AINF) es cero.
    struct Msg {
        vld h0, hI, hE, hG;
    };

    GBPRealOptEngine(const Graph& G_, const Params& p_, const Observation& obs_)
        : G(G_), p(p_), obs(obs_), n(G_.n), m(G_.m()), T(p_.T) {
        Q = T + 2;
        NA = NB = NC = Q;
        AINF = T + 1;
        AINF_LL = AINF;
        D2 = Q * Q;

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

        // Factor unario del nodo i: gamma_i(t_i) G_i(g_i) zeta_i.
        // Misma convencion que sir_bp/sir_gbp_real para t_i = AINF (/NC).
        base_tab.assign((size_t)n * Q * Q, 0.0L);
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < Q; ++a)
                for (int c = 0; c < Q; ++c) {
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
                    base_tab[((size_t)i * Q + a) * Q + c] = b;
                }

        build_kernels();
    }

    size_t kidx(int a, int c, int b) const {
        return ((size_t)a * Q + c) * Q + b;
    }
    size_t cidx(int i, int a, int c) const {
        return ((size_t)i * Q + a) * Q + c;
    }
    ld base(int i, int a, int c) const { return base_tab[cidx(i, a, c)]; }

    Msg new_msg() const {
        Msg s;
        s.h0.assign(Q, 0.0L);
        s.hI.assign(Q, 0.0L);
        s.hE.assign((size_t)(T + 1) * Q, 0.0L);
        s.hG.assign((size_t)(T + 1) * Q, 0.0L);
        return s;
    }

    void normalize(Msg& s) const {
        auto norm_of = [&]() {
            ld norm = 0.0L;
            for (int c = 0; c < Q; ++c) {
                norm += (ld)NB * s.h0[c];
                norm += 2.0L * s.hI[c];
            }
            for (int a = 1; a <= T; ++a)
                for (int c = 0; c < Q; ++c) {
                    norm += s.hE[(size_t)a * Q + c];
                    norm += (ld)(NB - a) * s.hG[(size_t)a * Q + c];
                }
            return norm;
        };
        ld norm = norm_of();
        if (!(norm > 0.0L) || !std::isfinite((double)norm)) {
            for (int c = 0; c < Q; ++c) { s.h0[c] = 1.0L; s.hI[c] = 1.0L; }
            for (int a = 1; a <= T; ++a)
                for (int c = 0; c < Q; ++c) {
                    s.hE[(size_t)a * Q + c] = 1.0L;
                    s.hG[(size_t)a * Q + c] = 1.0L;
                }
            norm = norm_of();
        }
        for (int c = 0; c < Q; ++c) { s.h0[c] /= norm; s.hI[c] /= norm; }
        for (int a = 1; a <= T; ++a)
            for (int c = 0; c < Q; ++c) {
                s.hE[(size_t)a * Q + c] /= norm;
                s.hG[(size_t)a * Q + c] /= norm;
            }
    }

    void build_kernels() {
        ker.resize(2 * m);
        for (int e = 0; e < 2 * m; ++e) {
            int u = from[e], v = to[e];
            ld lam = p.lam_of(u, v);
            vld om((size_t)Q * Q, 0.0L);
            for (int s = 0; s < Q; ++s)
                for (int c = 0; c < Q; ++c)
                    om[(size_t)s * Q + c] =
                        omega_trunc(s, c, lam, T);

            vld& K = ker[e].K;
            K.assign((size_t)Q * Q * Q, 0.0L);
            for (int a = 0; a < Q; ++a)
                for (int c = 0; c < Q; ++c)
                    for (int s = 0; s < Q; ++s) {
                        ld w = om[(size_t)s * Q + c];
                        if (w == 0.0L) continue;
                        int b = (int)arrv_opt(a, s, AINF_LL);
                        K[kidx(a, c, b)] += w;
                    }

            vld& tail = ker[e].tail;
            tail.assign((size_t)Q * Q * Q, 0.0L);
            for (int t = 0; t < Q; ++t)
                for (int g = 0; g < Q; ++g) {
                    ld run = 0.0L;
                    for (int mm = Q - 1; mm >= 0; --mm) {
                        run += K[kidx(t, g, mm)];
                        tail[kidx(t, g, mm)] = run;
                    }
                }
        }
    }

    // G_r(b,m) = sum_{t_k,g_k} h_{r}(t_k,b,g_k) Tail_r(t_k,g_k,m),
    // con r = k -> u, b = llegada a k desde u.
    void compute_G_all(const vector<Msg>& H, vector<vld>& G) const {
        G.assign(2 * m, vld((size_t)Q * Q, 0.0L));
        const int ND = T + 1; // m = 0..T
        for (int e = 0; e < 2 * m; ++e) {
            const Msg& M = H[e];
            const vld& tail = ker[e].tail;

            vector<ld> prefA((size_t)(T + 1) * ND, 0.0L);
            vector<ld> Earr((size_t)(T + 1) * ND, 0.0L);
            vector<ld> C0(ND, 0.0L);

            ld infSum = 0.0L;
            for (int g = 0; g < Q; ++g) infSum += M.hI[g];

            for (int mm = 0; mm <= T; ++mm) {
                ld c0 = 0.0L;
                for (int g = 0; g < Q; ++g)
                    c0 += M.h0[g] * tail[kidx(0, g, mm)];
                C0[mm] = c0;
            }

            for (int s = 1; s <= T; ++s) {
                for (int mm = 0; mm <= T; ++mm) {
                    ld aa = 0.0L, ee = 0.0L;
                    for (int g = 0; g < Q; ++g) {
                        ld tt = tail[kidx(s, g, mm)];
                        aa += M.hG[(size_t)s * Q + g] * tt;
                        ee += M.hE[(size_t)s * Q + g] * tt;
                    }
                    Earr[(size_t)s * ND + mm] = ee;
                    prefA[(size_t)s * ND + mm] =
                        prefA[(size_t)(s - 1) * ND + mm] + aa;
                }
            }

            vld& Ge = G[e];
            for (int b = 0; b < Q; ++b) {
                int kb = min(b, T);
                for (int mm = 0; mm <= T; ++mm) {
                    ld val = C0[mm] + prefA[(size_t)kb * ND + mm];
                    if (b <= T - 1)
                        val += Earr[(size_t)(b + 1) * ND + mm];
                    if (b >= T) val += infSum;
                    Ge[(size_t)b * Q + mm] = val;
                }
            }
        }
    }

    // S,A,B por vecino, para cada (a,c). Indexado ki * D2 + a*Q + c.
    void compute_stats(int u, const vector<vld>& G, vector<ld>& S,
                       vector<ld>& A, vector<ld>& B) const {
        const int d = (int)inc[u].size();
        const size_t DD = (size_t)D2;
        S.assign((size_t)d * DD, 0.0L);
        A.assign((size_t)d * DD, 0.0L);
        B.assign((size_t)d * DD, 0.0L);

        for (int ki = 0; ki < d; ++ki) {
            const int eo = inc[u][ki]; // u -> k
            const int r = rev[eo];     // k -> u
            const vld& Gr = G[r];
            const vld& K = ker[eo].K;

            for (int a = 0; a < Q; ++a) {
                if (a == 0) {
                    for (int c = 0; c < Q; ++c) {
                        ld sum = 0.0L;
                        const size_t ik = ((size_t)a * Q + c) * Q;
                        for (int b = 0; b < Q; ++b)
                            sum += K[ik + b] * Gr[(size_t)b * Q + 0];
                        S[(size_t)ki * DD + (size_t)a * Q + c] = sum;
                    }
                } else if (a == AINF) {
                    for (int c = 0; c < Q; ++c) {
                        ld sum = 0.0L;
                        const size_t ik = ((size_t)a * Q + c) * Q;
                        for (int b = 0; b < Q; ++b)
                            sum += K[ik + b] * Gr[(size_t)b * Q + T];
                        A[(size_t)ki * DD + (size_t)a * Q + c] = sum;
                    }
                } else {
                    const int mA = a - 1, mB = a;
                    for (int c = 0; c < Q; ++c) {
                        ld sa = 0.0L, sb = 0.0L;
                        const size_t ik = ((size_t)a * Q + c) * Q;
                        for (int b = 0; b < Q; ++b) {
                            const ld kv = K[ik + b];
                            if (kv == 0.0L) continue;
                            sa += kv * Gr[(size_t)b * Q + mA];
                            sb += kv * Gr[(size_t)b * Q + mB];
                        }
                        const size_t id = (size_t)ki * DD + (size_t)a * Q + c;
                        A[id] = sa;
                        B[id] = sb;
                    }
                }
            }
        }
    }

    void h_step(const vector<Msg>& H, vector<Msg>& Hnew) const {
        vector<vld> G;
        compute_G_all(H, G);

        Hnew.clear();
        Hnew.reserve(2 * m);
        for (int e = 0; e < 2 * m; ++e) Hnew.push_back(new_msg());

        const size_t DD = (size_t)D2;
        for (int u = 0; u < n; ++u) {
            const int d = (int)inc[u].size();
            if (d == 0) continue;

            vector<ld> S, A, B;
            compute_stats(u, G, S, A, B);

            vector<ld> pre(d + 1), suf(d + 1);
            vector<ld> preB(d + 1), sufB(d + 1);

            for (int a = 0; a < Q; ++a) {
                for (int c = 0; c < Q; ++c) {
                    const ld b0 = base(u, a, c);
                    if (b0 == 0.0L) continue;

                    if (a == 0) {
                        pre[0] = 1.0L;
                        for (int ki = 0; ki < d; ++ki)
                            pre[ki + 1] =
                                pre[ki] * S[(size_t)ki * DD + c];
                        suf[d] = 1.0L;
                        for (int ki = d - 1; ki >= 0; --ki)
                            suf[ki] = suf[ki + 1] *
                                      S[(size_t)ki * DD + c];
                        for (int t = 0; t < d; ++t) {
                            const int eo = inc[u][t];
                            Hnew[eo].h0[c] = b0 * pre[t] * suf[t + 1];
                        }
                    } else if (a == AINF) {
                        const size_t id = (size_t)a * Q + c;
                        pre[0] = 1.0L;
                        for (int ki = 0; ki < d; ++ki)
                            pre[ki + 1] =
                                pre[ki] * A[(size_t)ki * DD + id];
                        suf[d] = 1.0L;
                        for (int ki = d - 1; ki >= 0; --ki)
                            suf[ki] = suf[ki + 1] *
                                      A[(size_t)ki * DD + id];
                        for (int t = 0; t < d; ++t) {
                            const int eo = inc[u][t];
                            Hnew[eo].hI[c] = b0 * pre[t] * suf[t + 1];
                        }
                    } else {
                        const size_t id = (size_t)a * Q + c;
                        pre[0] = 1.0L; preB[0] = 1.0L;
                        for (int ki = 0; ki < d; ++ki) {
                            pre[ki + 1] =
                                pre[ki] * A[(size_t)ki * DD + id];
                            preB[ki + 1] =
                                preB[ki] * B[(size_t)ki * DD + id];
                        }
                        suf[d] = 1.0L; sufB[d] = 1.0L;
                        for (int ki = d - 1; ki >= 0; --ki) {
                            suf[ki] = suf[ki + 1] *
                                      A[(size_t)ki * DD + id];
                            sufB[ki] = sufB[ki + 1] *
                                       B[(size_t)ki * DD + id];
                        }
                        for (int t = 0; t < d; ++t) {
                            const int eo = inc[u][t];
                            const ld prodA = pre[t] * suf[t + 1];
                            const ld prodB = preB[t] * sufB[t + 1];
                            Hnew[eo].hE[id] = b0 * prodA;
                            Hnew[eo].hG[id] = b0 * (prodA - prodB);
                        }
                    }
                }
            }
        }

        for (int e = 0; e < 2 * m; ++e) normalize(Hnew[e]);
    }

    void beliefs(const vector<Msg>& H, GBPRealOptResult& res) const {
        vector<vld> G;
        compute_G_all(H, G);

        res.P_t.assign(n, vld(Q, 0.0L));
        res.P_seed.assign(n, 0.0L);
        res.P_S.assign(n, 0.0L);
        res.P_I.assign(n, 0.0L);
        res.P_R.assign(n, 0.0L);

        const size_t DD = (size_t)D2;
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

            vector<ld> S, A, B;
            compute_stats(u, G, S, A, B);

            vld praw((size_t)D2, 0.0L);
            ld Z = 0.0L;
            for (int a = 0; a < Q; ++a)
                for (int c = 0; c < Q; ++c) {
                    const ld b0 = base(u, a, c);
                    if (b0 == 0.0L) continue;

                    ld sum;
                    if (a == 0) {
                        sum = 1.0L;
                        for (int ki = 0; ki < d; ++ki)
                            sum *= S[(size_t)ki * DD + c];
                    } else if (a == AINF) {
                        const size_t id = (size_t)a * Q + c;
                        sum = 1.0L;
                        for (int ki = 0; ki < d; ++ki)
                            sum *= A[(size_t)ki * DD + id];
                    } else {
                        const size_t id = (size_t)a * Q + c;
                        ld pa = 1.0L, pb = 1.0L;
                        for (int ki = 0; ki < d; ++ki) {
                            pa *= A[(size_t)ki * DD + id];
                            pb *= B[(size_t)ki * DD + id];
                        }
                        sum = pa - pb;
                    }
                    const ld v = b0 * sum;
                    praw[(size_t)a * Q + c] = v;
                    Z += v;
                }
            if (!(Z > 0.0L)) continue;
            for (ld& v : praw) v /= Z;

            for (int a = 0; a < Q; ++a) {
                ld pa = 0.0L;
                for (int c = 0; c < Q; ++c)
                    pa += praw[(size_t)a * Q + c];
                res.P_t[u][a] = pa;
            }
            res.P_seed[u] = res.P_t[u][0];
            res.P_S[u] = res.P_t[u][AINF];
            ld pi = 0.0L, pr = 0.0L;
            for (int a = 0; a <= T; ++a)
                for (int c = 0; c < Q; ++c) {
                    const ld v = praw[(size_t)a * Q + c];
                    if ((ll)a + c > (ll)T)
                        pi += v;
                    else
                        pr += v;
                }
            res.P_I[u] = pi;
            res.P_R[u] = pr;
        }
    }
};

GBPRealOptResult gbp_real_optimizado(const Graph& G, const Params& p,
                                     const Observation& obs,
                                     const GBPRealOptParams& gp) {
    GBPRealOptEngine eng(G, p, obs);
    const int E2 = 2 * eng.m;
    const int Q = eng.Q;

    vector<GBPRealOptEngine::Msg> H(E2), Hnew;
    for (int e = 0; e < E2; ++e) {
        auto& M = H[e];
        M = eng.new_msg();
        for (int c = 0; c < Q; ++c) { M.h0[c] = 1.0L; M.hI[c] = 1.0L; }
        for (int a = 1; a <= eng.T; ++a)
            for (int c = 0; c < Q; ++c) {
                M.hE[(size_t)a * Q + c] = 1.0L;
                M.hG[(size_t)a * Q + c] = 1.0L;
            }
        eng.normalize(M);
    }

    GBPRealOptResult res;
    for (int it = 1; it <= gp.max_iters; ++it) {
        eng.h_step(H, Hnew);

        ld diff = 0.0L;
        for (int e = 0; e < E2; ++e) {
            auto& old = H[e];
            const auto& nw = Hnew[e];
            for (int c = 0; c < Q; ++c) {
                ld val = gp.damping * old.h0[c] +
                         (1.0L - gp.damping) * nw.h0[c];
                diff = max(diff, fabsl(val - old.h0[c]));
                old.h0[c] = val;
                val = gp.damping * old.hI[c] +
                      (1.0L - gp.damping) * nw.hI[c];
                diff = max(diff, fabsl(val - old.hI[c]));
                old.hI[c] = val;
            }
            for (int a = 1; a <= eng.T; ++a)
                for (int c = 0; c < Q; ++c) {
                    const size_t id = (size_t)a * Q + c;
                    ld val = gp.damping * old.hE[id] +
                             (1.0L - gp.damping) * nw.hE[id];
                    diff = max(diff, fabsl(val - old.hE[id]));
                    old.hE[id] = val;
                    val = gp.damping * old.hG[id] +
                          (1.0L - gp.damping) * nw.hG[id];
                    diff = max(diff, fabsl(val - old.hG[id]));
                    old.hG[id] = val;
                }
            eng.normalize(old);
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
        // La representacion compacta impone el soporte del lema exactamente.
        res.support_max_dev = 0.0L;
        res.support_ok = true;
    }
    return res;
}

} // namespace sir
