#include "sir_bp.hpp"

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

struct BPEngine {
    const Graph& G;
    const Params& p;
    const Observation& obs;
    int n, m, T, NA, NB, NC, D;
    ll AINF;

    vector<int> from, to, rev;
    vector<vector<int>> inc;
    vector<vld> psi2var, var2psi;
    vector<ld> Wtab;          // W(a,b,c) precalculado
    vector<vld> base_tab;     // base_i(a,c) precalculado

    BPEngine(const Graph& G_, const Params& p_, const Observation& obs_)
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

        // base_i(a,c) agrupa todos los factores unarios del nodo i:
        //   gamma_i(t_i) * G_i(g_i) * zeta_i(t_i,g_i,x_i^T)
        // (para t_i=TINF se marginaliza g_i, de ahi el /NC). El factor de
        // activacion phi_i = delta(t_i,0) + delta(t_i,1+min t'_i) se aplica
        // aparte en psi_value()/psi_step().
        base_tab.assign(n, vld(NA * NC, 0.0L));
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < NA; ++a)
                for (int c = 0; c < NC; ++c) {
                    ld b;
                    if (a == 0)
                        b = p.gamma_of(i) * recovery_pmf(p.mu_of(i), c, T) *
                            observation_zeta(0, c, obs.state[i], T);
                    else if (a == AINF)
                        b = (1.0L - p.gamma_of(i)) *
                            observation_zeta(AINF, c, obs.state[i], T) / (ld)NC;
                    else
                        b = (1.0L - p.gamma_of(i)) *
                            recovery_pmf(p.mu_of(i), c, T) *
                            observation_zeta(a, c, obs.state[i], T);
                    base_tab[i][a * NC + c] = b;
                }
    }

    int idx(int a, int b, int c) const { return (a * NB + b) * NC + c; }

    // Densidad de retardo omega(b - a | g) del modelo de Altarelli, con a,b in
    // {0..T, AINF} y g in {0..T, GINF}. W *no* impone la orientacion: solo
    // evalua omega; el emparejamiento correcto de (t_i, t'_j, g_i) lo hace
    // phi_value().
    //
    // Convencion de variable de arista dirigida e = i->j (importante):
    //   z_e = (t_i, t'_i, g_i),  t'_i = t_j + s_{ji},
    // es decir, la componente de "llegada" es la que entra en i por j (no la
    // que sale hacia j). La variable reversa z_rev=(t_j,t'_j,g_j) guarda el
    // retardo simetrico; al pasar de un nodo a otro las dos componentes se
    // transponen. Con esto
    //   phi_ij = omega_ij(t'_j - t_i | g_i) * omega_ji(t'_i - t_j | g_j),
    // y por eso phi_value() cruza x[0] con y[1] y y[0] con x[1].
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

    // Valor del factor de nodo psi_i para una asignacion de sus aristas
    // incidentes (estados (a,b,c) en el orden de inc[i]).
    ld psi_value(int i, const vector<array<int, 3>>& st) const {
        int d = (int)st.size();
        if (d == 0) return 1.0L;
        int a = st[0][0], c = st[0][2];
        for (int k = 0; k < d; ++k)
            if (st[k][0] != a || st[k][2] != c) return 0.0L;

        ld base = base_tab[i][a * NC + c];
        if (base == 0.0L) return 0.0L;
        if (a == 0) return base;
        if (a == AINF) {
            for (int k = 0; k < d; ++k)
                if (st[k][1] < T) return 0.0L;
            return base;
        }
        int mn = st[0][1];
        for (int k = 1; k < d; ++k) mn = min(mn, st[k][1]);
        return (mn == a - 1) ? base : 0.0L;
    }

    // Valor del factor de par phi_ij. x = z_e = (t_i,t'_i,g_i);
    // y = z_rev = (t_j,t'_j,g_j). La transposicion es intencionada:
    //   phi_ij = W(t_i, t'_j, g_i) * W(t_j, t'_i, g_j)
    //         = omega_ij(t'_j - t_i | g_i) * omega_ji(t'_i - t_j | g_j),
    // que es el factor de Altarelli (notese W(x[0], y[1], x[2])).
    ld phi_value(int e, const array<int, 3>& x, const array<int, 3>& y) const {
        (void)e;
        return Wtab[idx(x[0], y[1], x[2])] * Wtab[idx(y[0], x[1], y[2])];
    }

    // Energia libre de Bethe F ~ -ln Z. Requiere grado <= max_deg.
    ld free_energy(int max_deg) const {
        ld F = 0.0L;

        // Factores de nodo psi_i
        for (int i = 0; i < n; ++i) {
            int d = (int)inc[i].size();
            if (d == 0) continue;
            if (d > max_deg) return numeric_limits<ld>::quiet_NaN();
            vector<array<int, 3>> st(d);
            ld Zf = 0.0L;
            auto rec = [&](auto&& self, int k) -> void {
                if (k == d) {
                    ld val = psi_value(i, st);
                    for (int q = 0; q < d; ++q) {
                        int a = st[q][0], b = st[q][1], c = st[q][2];
                        val *= var2psi[inc[i][q]][idx(a, b, c)];
                    }
                    Zf += val;
                    return;
                }
                for (int a = 0; a < NA; ++a)
                    for (int b = 0; b < NB; ++b)
                        for (int c = 0; c < NC; ++c) {
                            st[k] = {a, b, c};
                            self(self, k + 1);
                        }
            };
            rec(rec, 0);
            if (Zf <= 0.0L) continue;

            ld Hf = 0.0L, Ef = 0.0L;
            auto rec2 = [&](auto&& self, int k) -> void {
                if (k == d) {
                    ld pv = psi_value(i, st);
                    ld val = pv;
                    for (int q = 0; q < d; ++q) {
                        int a = st[q][0], b = st[q][1], c = st[q][2];
                        val *= var2psi[inc[i][q]][idx(a, b, c)];
                    }
                    if (val == 0.0L) return;
                    ld bb = val / Zf;
                    Hf -= bb * logl(bb);
                    Ef += bb * (-logl(pv));
                    return;
                }
                for (int a = 0; a < NA; ++a)
                    for (int b = 0; b < NB; ++b)
                        for (int c = 0; c < NC; ++c) {
                            st[k] = {a, b, c};
                            self(self, k + 1);
                        }
            };
            rec2(rec2, 0);
            F += Ef - Hf;
        }

        // Factores de par phi_ij (una vez por arista no dirigida)
        for (int e = 0; e < 2 * m; e += 2) {
            int r = rev[e];
            ld Zf = 0.0L;
            for (int x = 0; x < D; ++x)
                for (int y = 0; y < D; ++y) {
                    int a1 = x / (NB * NC), rem = x % (NB * NC);
                    int b1 = rem / NC, c1 = rem % NC;
                    int a2 = y / (NB * NC), rem2 = y % (NB * NC);
                    int b2 = rem2 / NC, c2 = rem2 % NC;
                    array<int, 3> sx{a1, b1, c1}, sy{a2, b2, c2};
                    ld fv = phi_value(e, sx, sy);
                    if (fv == 0.0L) continue;
                    Zf += fv * psi2var[e][x] * psi2var[r][y];
                }
            if (Zf <= 0.0L) continue;

            ld Hf = 0.0L, Ef = 0.0L;
            for (int x = 0; x < D; ++x)
                for (int y = 0; y < D; ++y) {
                    int a1 = x / (NB * NC), rem = x % (NB * NC);
                    int b1 = rem / NC, c1 = rem % NC;
                    int a2 = y / (NB * NC), rem2 = y % (NB * NC);
                    int b2 = rem2 / NC, c2 = rem2 % NC;
                    array<int, 3> sx{a1, b1, c1}, sy{a2, b2, c2};
                    ld fv = phi_value(e, sx, sy);
                    if (fv == 0.0L) continue;
                    ld val = fv * psi2var[e][x] * psi2var[r][y];
                    if (val == 0.0L) continue;
                    ld bb = val / Zf;
                    Hf -= bb * logl(bb);
                    Ef += bb * (-logl(fv));
                }
            F += Ef - Hf;
        }

        // Variables z_e: coeficiente (n_v - 1) = 1 (n_v = 2)
        for (int e = 0; e < 2 * m; ++e) {
            ld Zb = 0.0L;
            for (int x = 0; x < D; ++x) Zb += psi2var[e][x] * var2psi[e][x];
            if (Zb <= 0.0L) continue;
            ld Hv = 0.0L;
            for (int x = 0; x < D; ++x) {
                ld bb = psi2var[e][x] * var2psi[e][x] / Zb;
                if (bb > 0.0L) Hv -= bb * logl(bb);
            }
            F += Hv;
        }
        return F;
    }

    // m_{psi_i -> z_{i->j}} para todas las aristas.
    void psi_step(vector<vld>& out) const {
        out.assign(2 * m, vld(D, 0.0L));
        for (int i = 0; i < n; ++i) {
            const auto& incs = inc[i];
            int d = (int)incs.size();
            if (d == 0) continue;

            for (int a = 0; a < NA; ++a) {
                for (int c = 0; c < NC; ++c) {
                    ld base = base_tab[i][a * NC + c];
                    if (base == 0.0L) continue;

                    vector<ld> S(d, 0.0L), A(d, 0.0L), B(d, 0.0L);
                    for (int k = 0; k < d; ++k) {
                        const vld& v = var2psi[incs[k]];
                        ld s = 0.0L, aa = 0.0L, bb = 0.0L;
                        for (int b = 0; b < NB; ++b) {
                            ld val = v[idx(a, b, c)];
                            s += val;
                            if (a == 0) {
                                // semilla: sin restriccion sobre b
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
                        vld& o = out[incs[t]];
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
                            o[idx(a, b, c)] = base * val;
                        }
                    }
                }
            }
            for (int e : incs) normalize(out[e]);
        }
    }

    // m_{phi_ij -> z_{i->j}} a partir de m_{psi_j -> z_{j->i}}.
    void phi_step(const vector<vld>& psi_in, vector<vld>& out) const {
        out.assign(2 * m, vld(D, 0.0L));
        for (int e = 0; e < 2 * m; ++e) {
            int r = rev[e];
            vector<vld> H(NB, vld(NB, 0.0L));
            for (int bi = 0; bi < NB; ++bi)
                for (int aj = 0; aj < NA; ++aj)
                    for (int cj = 0; cj < NC; ++cj) {
                        ld mv = psi_in[r][idx(aj, bi, cj)];
                        if (mv == 0.0L) continue;
                        for (int bj = 0; bj < NB; ++bj) {
                            ld w = Wtab[idx(aj, bj, cj)];
                            if (w != 0.0L) H[bi][bj] += w * mv;
                        }
                    }

            vld o(D, 0.0L);
            for (int ai = 0; ai < NA; ++ai)
                for (int ci = 0; ci < NC; ++ci)
                    for (int bj = 0; bj < NB; ++bj) {
                        ld s = 0.0L;
                        for (int bi = 0; bi < NB; ++bi) {
                            ld w = Wtab[idx(ai, bi, ci)];
                            if (w != 0.0L) s += w * H[bi][bj];
                        }
                        o[idx(ai, bj, ci)] = s;
                    }
            normalize(o);
            out[e] = o;
        }
    }
};

} // namespace

BPResult bp(const Graph& G, const Params& p, const Observation& obs,
            const BPParams& bp_par) {
    BPEngine eng(G, p, obs);
    const int E2 = 2 * eng.m;
    const int D = eng.D;
    const int n = G.n;
    const int T = p.T;
    const int NA = eng.NA, NB = eng.NB, NC = eng.NC;
    const ll AINF = eng.AINF;

    eng.var2psi.assign(E2, vld(D, 1.0L / D));
    eng.psi2var.assign(E2, vld(D, 1.0L / D));

    vector<vld> psi_new, phi_new;
    BPResult res;
    for (int it = 1; it <= bp_par.max_iters; ++it) {
        eng.psi_step(psi_new);
        ld diff = 0.0L;
        for (int e = 0; e < E2; ++e) {
            for (int x = 0; x < D; ++x) {
                ld val = bp_par.damping * eng.psi2var[e][x] +
                         (1.0L - bp_par.damping) * psi_new[e][x];
                diff = max(diff, fabsl(val - eng.psi2var[e][x]));
                eng.psi2var[e][x] = val;
            }
            normalize(eng.psi2var[e]);
        }
        eng.phi_step(eng.psi2var, phi_new);
        for (int e = 0; e < E2; ++e) {
            for (int x = 0; x < D; ++x) {
                ld val = bp_par.damping * eng.var2psi[e][x] +
                         (1.0L - bp_par.damping) * phi_new[e][x];
                diff = max(diff, fabsl(val - eng.var2psi[e][x]));
                eng.var2psi[e][x] = val;
            }
            normalize(eng.var2psi[e]);
        }
        res.iters = it;
        res.residual = diff;
        if (diff < bp_par.tol) {
            res.converged = true;
            break;
        }
    }

    if (bp_par.compute_free_energy) {
        ld F = eng.free_energy(bp_par.fe_max_degree);
        if (!std::isnan(F)) {
            res.logZ = -F;
            res.fe_computed = true;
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
            bel[x] = eng.psi2var[e][x] * eng.var2psi[e][x];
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
